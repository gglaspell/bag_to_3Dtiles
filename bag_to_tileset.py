#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bag_to_tileset.py

ROS 2 bag -> registered point cloud -> georeferenced 3D Tiles (PNTS / tileset.json).

Pipeline:
1. Read sensor_msgs/NavSatFix messages -> average GPS origin (lat0, lon0, alt0).
2. Read PointCloud2 frames, register with ICP + pose graph optimisation.
3. Merge, voxel-downsample, outlier-filter (ROR, SOR, DBSCAN).
4. Optional floor leveling.
5. Transform local ENU frame -> ECEF (EPSG:4978) using pyproj.
6. Save georeferenced float64 PLY.
7. Call py3dtiles.convert() -> tileset.json + *.pnts files.
"""

import argparse
import bisect
import copy
import math
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from pyproj import CRS, Transformer
from py3dtiles.convert import convert as py3dtiles_convert
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

# ROS 2 CDR deserialization typestore
TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)

# sensor_msgs/PointField datatypes: 7 = FLOAT32, 8 = FLOAT64
_POINTFIELD_TO_DTYPE = {
    7: np.float32,
    8: np.float64,
}

# NavSatFix status constants
_GPS_STATUS_NO_FIX = -1

# ---------------------------------------------------------------------------
# PointCloud2 -> Open3D PointCloud (XYZ only)
# ---------------------------------------------------------------------------

def convert_ros_pc2_to_o3d(msg):
    """Convert ROS 2 sensor_msgs/PointCloud2 to Open3D PointCloud (XYZ only).

    Returns o3d.geometry.PointCloud or None.
    """
    try:
        fields = {f.name: (int(f.offset), int(f.datatype)) for f in msg.fields}
        if "x" not in fields or "y" not in fields or "z" not in fields:
            return None

        x_off, x_dt = fields["x"]
        y_off, y_dt = fields["y"]
        z_off, z_dt = fields["z"]

        if (x_dt not in _POINTFIELD_TO_DTYPE
                or y_dt not in _POINTFIELD_TO_DTYPE
                or z_dt not in _POINTFIELD_TO_DTYPE):
            return None

        if not (x_dt == y_dt == z_dt):
            print("Warning: mixed XYZ field types in PointCloud2 message; skipping frame.")
            return None

        np_dt = _POINTFIELD_TO_DTYPE[x_dt]
        n_points = int(msg.width) * int(msg.height)
        if n_points <= 0:
            return None

        itemsize = int(msg.point_step)
        if itemsize <= 0:
            return None

        dtype = np.dtype({
            "names": ["x", "y", "z"],
            "formats": [np_dt, np_dt, np_dt],
            "offsets": [x_off, y_off, z_off],
            "itemsize": itemsize,
        })

        arr = np.frombuffer(msg.data, dtype=dtype, count=n_points)
        pts = np.empty((n_points, 3), dtype=np.float64)
        pts[:, 0] = arr["x"]
        pts[:, 1] = arr["y"]
        pts[:, 2] = arr["z"]

        mask = np.isfinite(pts).all(axis=1)
        pts = pts[mask]
        if pts.shape[0] < 10:
            return None

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        return pcd

    except Exception:
        return None


# ---------------------------------------------------------------------------
# Odometry -> 4x4 transform
# ---------------------------------------------------------------------------

def get_odom_transform(odom_msg):
    """Extract 4x4 transform from nav_msgs/Odometry pose."""
    try:
        pos = odom_msg.pose.pose.position
        quat = odom_msg.pose.pose.orientation
        t = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
        rot = R.from_quat([quat.x, quat.y, quat.z, quat.w]).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot
        T[:3, 3] = t
        return T
    except Exception:
        return None


def get_closest_timestamp(ts, sorted_keys):
    """O(log N) bisect-based lookup of the closest timestamp."""
    if not sorted_keys:
        return None
    idx = bisect.bisect_left(sorted_keys, ts)
    if idx == 0:
        return sorted_keys[0]
    if idx == len(sorted_keys):
        return sorted_keys[-1]
    before, after = sorted_keys[idx - 1], sorted_keys[idx]
    return before if (ts - before) <= (after - ts) else after


# ---------------------------------------------------------------------------
# Registration helpers (FPFH + RANSAC + ICP) for loop closure
# ---------------------------------------------------------------------------

def compute_fpfh_descriptor(pcd, voxel_size):
    """Compute FPFH feature descriptor. Estimates normals in-place if missing."""
    radius_normal = voxel_size * 2.0
    radius_feature = voxel_size * 5.0
    if not pcd.has_normals():
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=radius_normal, max_nn=30
            )
        )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100),
    )
    return fpfh


def ransac_coarse_alignment(source, target, source_fpfh, target_fpfh,
                            voxel_size, ransac_thresh_mult=5.0):
    """RANSAC feature-matching coarse alignment (PointToPoint)."""
    distance_threshold = voxel_size * float(ransac_thresh_mult)
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source,
        target,
        source_fpfh,
        target_fpfh,
        mutual_filter=False,
        max_correspondence_distance=distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(distance_threshold),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(4000, 0.999),
    )
    if result.fitness > 0.1:
        return result.transformation
    return None


def detect_loop_closure(
    current_idx,
    current_pcd,
    current_fpfh,
    historical_pcds,
    historical_fpfhs,
    historical_poses,
    voxel_size,
    search_radius=10.0,
    loop_fitness_thresh=0.3,
    temporal_window=100,
):
    """Find loop closures via KD-tree + RANSAC coarse + ICP refine.

    Returns: list of (candidate_idx, transform, fitness)
    """
    if current_idx < temporal_window:
        return []

    search_indices = list(range(0, current_idx - temporal_window))
    if not search_indices:
        return []

    current_pos = historical_poses[current_idx][:3, 3]
    hist_positions = np.array(
        [historical_poses[i][:3, 3] for i in search_indices], dtype=np.float64
    )
    if hist_positions.shape[0] == 0:
        return []

    pos_pcd = o3d.geometry.PointCloud()
    pos_pcd.points = o3d.utility.Vector3dVector(hist_positions)
    kdtree = o3d.geometry.KDTreeFlann(pos_pcd)
    _, idxs, _ = kdtree.search_radius_vector_3d(current_pos, float(search_radius))
    if not idxs:
        return []

    candidate_indices = [search_indices[i] for i in idxs]

    loop_closures = []
    for cand_idx in candidate_indices:
        cand_fpfh = historical_fpfhs[cand_idx]
        if cand_fpfh is None:
            continue

        cand_pcd = copy.deepcopy(historical_pcds[cand_idx])
        coarse = ransac_coarse_alignment(
            current_pcd, cand_pcd, current_fpfh, cand_fpfh, voxel_size
        )
        if coarse is None:
            continue

        icp = o3d.pipelines.registration.registration_icp(
            current_pcd,
            cand_pcd,
            voxel_size * 2.0,
            coarse,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=20),
        )

        if icp.fitness >= float(loop_fitness_thresh):
            loop_closures.append((cand_idx, icp.transformation, icp.fitness))

    return loop_closures


# ---------------------------------------------------------------------------
# View-ray normal orientation helpers
# ---------------------------------------------------------------------------

def _safe_normalize(v, eps=1e-6):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.clip(n, eps, None)


def attach_view_rays_as_normals(pcd_world, sensor_origin_world):
    """Compute unit viewing rays (point -> sensor) and store in pcd_world.normals."""
    pts = np.asarray(pcd_world.points, dtype=np.float64)
    if pts.shape[0] == 0:
        return
    ray_dirs = sensor_origin_world.reshape(1, 3) - pts
    ray_dirs = _safe_normalize(ray_dirs)
    pcd_world.normals = o3d.utility.Vector3dVector(ray_dirs)


# ---------------------------------------------------------------------------
# GPS helpers
# ---------------------------------------------------------------------------

def parse_gps_fixes(bag_path, gps_topic, typestore):
    """Read all valid NavSatFix messages from the bag.

    Returns (lat0, lon0, alt0) averaged over all valid fixes.
    Hard-exits if the topic is absent or no valid fixes are found.
    """
    fixes = []

    with AnyReader([bag_path], default_typestore=typestore) as reader:
        conns = [c for c in reader.connections if c.topic == gps_topic]
        if not conns:
            sys.exit(
                f"Error: GPS topic '{gps_topic}' not found in bag. "
                f"Use --gps_topic to specify the correct topic name."
            )

        for conn, _ts, raw in reader.messages(connections=conns):
            try:
                msg = reader.deserialize(raw, conn.msgtype)
                status = int(msg.status.status)
                if status == _GPS_STATUS_NO_FIX:
                    continue
                lat = float(msg.latitude)
                lon = float(msg.longitude)
                alt = float(msg.altitude)
                if math.isfinite(lat) and math.isfinite(lon) and math.isfinite(alt):
                    fixes.append((lat, lon, alt))
            except Exception:
                continue

    if not fixes:
        sys.exit(
            f"Error: No valid GPS fixes found on topic '{gps_topic}'. "
            f"All messages had STATUS_NO_FIX or could not be parsed."
        )

    count = len(fixes)
    lat0 = sum(f[0] for f in fixes) / count
    lon0 = sum(f[1] for f in fixes) / count
    alt0 = sum(f[2] for f in fixes) / count

    if count == 1:
        print(f"GPS: 1 fix found -> using directly: lat={lat0:.7f}, lon={lon0:.7f}, alt={alt0:.3f}m")
    else:
        print(f"GPS: {count} fixes averaged -> lat={lat0:.7f}, lon={lon0:.7f}, alt={alt0:.3f}m")

    return lat0, lon0, alt0


# ---------------------------------------------------------------------------
# Georeferencing: local ENU -> ECEF
# ---------------------------------------------------------------------------

def enu_to_ecef_matrix(lat0_deg, lon0_deg, alt0_m):
    """Build the 3x3 rotation matrix that converts ENU offsets to ECEF offsets.

    Based on the standard ENU->ECEF Jacobian:
    R = [[-sin(lon),            cos(lon),           0       ],
         [-sin(lat)*cos(lon), -sin(lat)*sin(lon),  cos(lat) ],
         [ cos(lat)*cos(lon),  cos(lat)*sin(lon),  sin(lat) ]]
    """
    lat = math.radians(lat0_deg)
    lon = math.radians(lon0_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)
    R_enu_to_ecef = np.array([
        [-so,      co,      0.0],
        [-sl * co, -sl * so, cl ],
        [ cl * co,  cl * so, sl ],
    ], dtype=np.float64)
    return R_enu_to_ecef


def transform_local_enu_to_ecef(
    pts_enu: np.ndarray, lat0_deg: float, lon0_deg: float, alt0_m: float
) -> np.ndarray:
    """Convert local ENU points (float64, metres from origin) to ECEF XYZ (float64, metres)."""
    transformer = Transformer.from_crs(
        CRS.from_epsg(4326),
        CRS.from_epsg(4978),
        always_xy=True,
    )
    ox, oy, oz = transformer.transform(lon0_deg, lat0_deg, alt0_m)
    ecef_origin = np.array([ox, oy, oz], dtype=np.float64)
    R_mat = enu_to_ecef_matrix(lat0_deg, lon0_deg, alt0_m)
    pts_ecef = pts_enu @ R_mat.T + ecef_origin
    return pts_ecef


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def process_bag(args):
    bag_path = Path(args.bagpath)
    out_dir = Path(args.outputdir)

    # FIX: check bag existence before any I/O
    if not bag_path.exists():
        sys.exit(f"Error: Bag file not found: {bag_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    odom_max_latency_ns = int(args.odom_max_latency * 1e9)

    # -----------------------------------------------------------------------
    # 0) Read GPS origin
    # -----------------------------------------------------------------------
    print(f"Reading GPS fixes from topic: {args.gps_topic}")
    lat0, lon0, alt0 = parse_gps_fixes(bag_path, args.gps_topic, TYPESTORE)

    # -----------------------------------------------------------------------
    # 1) Read point clouds (and optional odometry)
    # -----------------------------------------------------------------------
    topics_to_read = [args.pc_topic]
    if args.odom_topic:
        topics_to_read.append(args.odom_topic)

    pointclouds = []   # list[(ts_ns, o3d.PointCloud)]
    odom_data = {}     # dict[ts_ns -> 4x4 ndarray]

    print(f"Reading bag: {bag_path}")
    print(f"Output dir:  {out_dir}")
    print(f"PointCloud topic: {args.pc_topic}")
    if args.odom_topic:
        print(f"Odometry topic:   {args.odom_topic} (max latency: {args.odom_max_latency}s)")
    print(
        f"Loop closure: "
        f"{'ENABLED (every ' + str(args.loop_closure_search_interval) + ' frames)' if args.enable_loop_closure else 'disabled'}"
    )

    with AnyReader([bag_path], default_typestore=TYPESTORE) as reader:
        conns = [c for c in reader.connections if c.topic in topics_to_read]
        if not conns:
            sys.exit(f"Error: No messages found for topics: {topics_to_read}")

        for conn, ts, raw in tqdm(reader.messages(connections=conns), desc="Reading messages"):
            try:
                msg = reader.deserialize(raw, conn.msgtype)
                if conn.topic == args.pc_topic:
                    pcd = convert_ros_pc2_to_o3d(msg)
                    if pcd is not None and len(pcd.points) >= 100:
                        pointclouds.append((ts, pcd))
                elif args.odom_topic and conn.topic == args.odom_topic:
                    T = get_odom_transform(msg)
                    if T is not None:
                        odom_data[ts] = T
            except Exception:
                continue

    if not pointclouds:
        sys.exit("Error: No valid point clouds were extracted.")

    print(f"Extracted {len(pointclouds)} point clouds")

    # FIX: scope odom_ts_sorted cleanly
    odom_ts_sorted = []
    if args.odom_topic:
        if len(odom_data) == 0:
            print(
                "Warning: Odometry topic specified but no messages were found. "
                "Falling back to identity initial guess for all frames."
            )
        else:
            print(f"Extracted {len(odom_data)} odometry messages")
            odom_ts_sorted = sorted(odom_data.keys())

    # -----------------------------------------------------------------------
    # 2) Pairwise ICP registration + pose graph
    # -----------------------------------------------------------------------
    posegraph = o3d.pipelines.registration.PoseGraph()
    current_transform = np.eye(4, dtype=np.float64)
    # FIX: store world pose directly (not its inverse)
    posegraph.nodes.append(
        o3d.pipelines.registration.PoseGraphNode(current_transform.copy())
    )

    _, source_raw = pointclouds[0]
    source = source_raw.voxel_down_sample(args.voxel_size)
    source.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=args.voxel_size * 2.0, max_nn=30
        )
    )

    accumulated_pcds = []
    accumulated_fpfhs = []
    accumulated_poses = []
    if args.enable_loop_closure:
        source_fpfh = compute_fpfh_descriptor(copy.deepcopy(source), args.voxel_size)
        accumulated_pcds = [source]
        accumulated_fpfhs = [source_fpfh]
        accumulated_poses = [current_transform.copy()]

    previous_odom_T = None
    if odom_ts_sorted:
        closest_ts = get_closest_timestamp(pointclouds[0][0], odom_ts_sorted)
        if closest_ts is not None and abs(closest_ts - pointclouds[0][0]) < odom_max_latency_ns:
            previous_odom_T = odom_data[closest_ts]

    successful_pc_indices = [0]
    loop_closures_found = 0

    print("Registering point clouds...")
    for i in tqdm(range(1, len(pointclouds)), desc="Registering"):
        ts, target_raw = pointclouds[i]

        target = target_raw.voxel_down_sample(args.voxel_size)
        target.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=args.voxel_size * 2.0, max_nn=30
            )
        )

        initial_guess = np.eye(4, dtype=np.float64)
        if odom_ts_sorted:
            closest_ts = get_closest_timestamp(ts, odom_ts_sorted)
            if closest_ts is not None and abs(closest_ts - ts) < odom_max_latency_ns:
                current_odom_T = odom_data[closest_ts]
                if previous_odom_T is not None:
                    initial_guess = np.linalg.inv(previous_odom_T) @ current_odom_T
                previous_odom_T = current_odom_T
            else:
                previous_odom_T = None
                initial_guess = np.eye(4, dtype=np.float64)

        try:
            reg = o3d.pipelines.registration.registration_icp(
                source,
                target,
                args.icp_dist_thresh,
                initial_guess,
                o3d.pipelines.registration.TransformationEstimationPointToPlane(),
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
            )
        except Exception:
            continue

        if reg.fitness < args.icp_fitness_thresh:
            continue

        # FIX: post-multiply to correctly chain relative transform onto world pose
        current_transform = current_transform @ reg.transformation

        # FIX: store world pose directly
        posegraph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(current_transform.copy())
        )

        information = np.eye(6, dtype=np.float64) * float(max(reg.fitness, 1e-6))
        posegraph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                len(posegraph.nodes) - 2,
                len(posegraph.nodes) - 1,
                reg.transformation,
                information,
                uncertain=False,
            )
        )

        if args.enable_loop_closure:
            do_lc = (i % args.loop_closure_search_interval == 0)
            target_fpfh = (
                compute_fpfh_descriptor(copy.deepcopy(target), args.voxel_size)
                if do_lc else None
            )
            accumulated_pcds.append(target)
            accumulated_fpfhs.append(target_fpfh)
            accumulated_poses.append(current_transform.copy())

            if do_lc:
                lcs = detect_loop_closure(
                    current_idx=len(accumulated_pcds) - 1,
                    current_pcd=target,
                    current_fpfh=target_fpfh,
                    historical_pcds=accumulated_pcds,
                    historical_fpfhs=accumulated_fpfhs,
                    historical_poses=accumulated_poses,
                    voxel_size=args.voxel_size,
                    search_radius=args.loop_closure_radius,
                    loop_fitness_thresh=args.loop_closure_fitness_thresh,
                    temporal_window=100,
                )
                for cand_idx, lc_T, lc_fit in lcs:
                    lc_info = np.eye(6, dtype=np.float64) * float(max(lc_fit, 1e-6) * 100.0)
                    posegraph.edges.append(
                        o3d.pipelines.registration.PoseGraphEdge(
                            cand_idx,
                            len(posegraph.nodes) - 1,
                            lc_T,
                            lc_info,
                            uncertain=True,
                        )
                    )
                    loop_closures_found += 1

        successful_pc_indices.append(i)
        source = target

    if len(posegraph.nodes) < 2:
        sys.exit(
            "Error: Registration failed (too few successful registrations). "
            "Try lowering --icp_fitness_thresh or increasing --icp_dist_thresh."
        )

    if args.enable_loop_closure:
        print(f"Loop closures detected: {loop_closures_found}")

    # -----------------------------------------------------------------------
    # 3) Pose graph global optimisation (Levenberg-Marquardt)
    # -----------------------------------------------------------------------
    print("Optimizing pose graph...")
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=args.icp_dist_thresh,
        edge_prune_threshold=0.25,
        reference_node=0,
    )
    try:
        o3d.pipelines.registration.global_optimization(
            posegraph,
            o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option,
        )
    except Exception as e:
        print(f"Warning: Global optimization failed: {e}")

    # -----------------------------------------------------------------------
    # 4) Merge clouds with view-ray normals
    # -----------------------------------------------------------------------
    print("Merging clouds (tracking viewing rays in normals)...")
    pcd_combined = o3d.geometry.PointCloud()

    for node_idx, pc_idx in tqdm(
        list(enumerate(successful_pc_indices)),
        desc="Merging",
        total=len(successful_pc_indices),
    ):
        _, pcd_raw = pointclouds[pc_idx]
        pose = np.asarray(posegraph.nodes[node_idx].pose, dtype=np.float64)

        pcd_world = copy.deepcopy(pcd_raw)
        pcd_world.transform(pose)

        sensor_origin = pose[:3, 3].copy()
        attach_view_rays_as_normals(pcd_world, sensor_origin)

        pcd_combined += pcd_world

    if len(pcd_combined.points) == 0:
        sys.exit("Error: Combined point cloud is empty.")

    # -----------------------------------------------------------------------
    # 5) Optional floor leveling
    # -----------------------------------------------------------------------
    if args.level_floor:
        print("Attempting floor leveling...")
        try:
            pcd_tmp = pcd_combined.voxel_down_sample(args.voxel_size * 2.0)
            plane_model, _ = pcd_tmp.segment_plane(
                distance_threshold=args.voxel_size * 2.0,
                ransac_n=3,
                num_iterations=1000,
            )
            a, b, c, _d = plane_model
            n = np.array([a, b, c], dtype=np.float64)
            n = n / (np.linalg.norm(n) + 1e-12)

            target_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if np.dot(n, target_n) < 0:
                n = -n

            v = np.cross(n, target_n)
            s = np.linalg.norm(v)
            if s > 1e-12:
                cang = float(np.dot(n, target_n))
                vx = np.array(
                    [[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]],
                    dtype=np.float64,
                )
                R3 = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - cang) / (s * s))

                pts = np.asarray(pcd_combined.points, dtype=np.float64)
                pts = pts @ R3.T
                pcd_combined.points = o3d.utility.Vector3dVector(pts)

                if pcd_combined.has_normals():
                    nr = np.asarray(pcd_combined.normals, dtype=np.float64)
                    nr = nr @ R3.T
                    pcd_combined.normals = o3d.utility.Vector3dVector(nr)

                print("Floor leveling applied.")
            else:
                print("Map is already level.")
        except Exception as e:
            print(f"Warning: Floor leveling failed: {e}")

    # -----------------------------------------------------------------------
    # 6) Cleaning: Voxel, ROR, SOR, DBSCAN
    # -----------------------------------------------------------------------
    print("Voxel downsampling (averages viewing rays)...")
    pcd_clean = pcd_combined.voxel_down_sample(args.voxel_size)

    print("Radius outlier removal...")
    try:
        pcd_tmp, _ = pcd_clean.remove_radius_outlier(nb_points=12, radius=args.voxel_size * 3.0)
        if len(pcd_tmp.points) > 0:
            pcd_clean = pcd_tmp
        else:
            print("Warning: ROR produced empty cloud; skipping.")
    except Exception as e:
        print(f"Warning: ROR failed ({e}); skipping.")

    print("Statistical outlier removal...")
    try:
        pcd_tmp, _ = pcd_clean.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        if len(pcd_tmp.points) > 0:
            pcd_clean = pcd_tmp
        else:
            print("Warning: SOR produced empty cloud; skipping.")
    except Exception as e:
        print(f"Warning: SOR failed ({e}); skipping.")

    print("DBSCAN noise removal (discard outlier noise, retain all valid clusters)...")
    try:
        labels = np.array(
            pcd_clean.cluster_dbscan(
                eps=args.voxel_size * 4.0, min_points=30, print_progress=False
            )
        )
        if len(labels) > 0 and labels.max() >= 0:
            # FIX: keep ALL valid cluster points (label >= 0), discard only noise (label == -1)
            pcd_tmp = pcd_clean.select_by_index(np.where(labels >= 0)[0])
            if len(pcd_tmp.points) > 0:
                pcd_clean = pcd_tmp
    except Exception as e:
        print(f"Warning: DBSCAN failed ({e}); skipping.")

    # -----------------------------------------------------------------------
    # 7) Georeference: local ENU -> ECEF
    # -----------------------------------------------------------------------
    print("Georeferencing: local ENU -> ECEF (EPSG:4978)...")
    pts_enu = np.asarray(pcd_clean.points, dtype=np.float64)
    pts_ecef = transform_local_enu_to_ecef(pts_enu, lat0, lon0, alt0)
    pcd_georef = o3d.geometry.PointCloud()
    pcd_georef.points = o3d.utility.Vector3dVector(pts_ecef)

    ply_path = out_dir / f"{bag_path.stem}_cloud_ecef.ply"
    o3d.io.write_point_cloud(str(ply_path), pcd_georef)
    print(f"Saved georeferenced point cloud: {ply_path}")
    print(f"  Points: {len(pcd_georef.points):,}")

    # -----------------------------------------------------------------------
    # 8) py3dtiles convert -> 3D Tiles
    # -----------------------------------------------------------------------
    print("Generating 3D Tiles (py3dtiles)...")
    ecef_crs = CRS.from_epsg(4978)
    try:
        py3dtiles_convert(
            ply_path,
            outfolder=out_dir,
            crs_in=ecef_crs,
            crs_out=ecef_crs,
            jobs=args.workers,
            overwrite=True,
        )
        tileset_path = out_dir / "tileset.json"
        print(f"3D Tiles written to:  {out_dir}")
        print(f"Tileset entry point:  {tileset_path}")
    except Exception as e:
        sys.exit(f"Error: py3dtiles conversion failed: {e}")

    print("Done.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Convert a ROS 2 bag with PointCloud2 + NavSatFix data into a "
            "georeferenced 3D Tiles point cloud tileset."
        )
    )

    parser.add_argument("bagpath",    help="Path to the ROS 2 bag file.")
    parser.add_argument("outputdir",  help="Flat directory to write all output files.")

    # Topics
    parser.add_argument("--pc_topic",   default="points",
                        help="PointCloud2 topic name. Default: points")
    parser.add_argument("--odom_topic", default=None,
                        help="Odometry topic for ICP initial guess (nav_msgs/Odometry). Optional.")
    parser.add_argument("--gps_topic",  default="/gps/fix",
                        help="NavSatFix topic for GPS georeferencing. Default: /gps/fix")

    # Registration
    parser.add_argument("--voxel_size",        type=float, default=0.05,
                        help="Voxel size for downsampling (m). Default: 0.05")
    parser.add_argument("--icp_dist_thresh",   type=float, default=0.2,
                        help="ICP max correspondence distance (m). Default: 0.2")
    parser.add_argument("--icp_fitness_thresh", type=float, default=0.6,
                        help="Minimum ICP fitness to accept a frame (0-1). Default: 0.6")
    parser.add_argument("--odom_max_latency",  type=float, default=0.5,
                        help="Max time difference (s) between a point cloud and its matched "
                             "odometry message. Default: 0.5")

    # Loop closure
    parser.add_argument("--enable_loop_closure", action="store_true", default=False,
                        help="Enable loop closure detection.")
    parser.add_argument("--loop_closure_radius", type=float, default=10.0,
                        help="Max distance to search for loop closures (m). Default: 10.0")
    parser.add_argument("--loop_closure_fitness_thresh", type=float, default=0.3,
                        help="Minimum ICP fitness for loop closure acceptance. Default: 0.3")
    parser.add_argument("--loop_closure_search_interval", type=int, default=10,
                        help="Frequency of loop closure search (every N frames). Default: 10")

    # Misc
    parser.add_argument("--level_floor", action="store_true",
                        help="Attempt to level the map using floor plane detection.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel worker threads for py3dtiles conversion. Default: 4")

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()
    process_bag(args)


if __name__ == "__main__":
    main()
