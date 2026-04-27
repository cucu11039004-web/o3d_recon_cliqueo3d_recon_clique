import math
import os, sys
import numpy as np
import open3d as o3d

pyexample_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(pyexample_path)

# sys.path.append(r"E:/A_study/Open3d/Open3D-master/examples/python/")
from open3d_example import *

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from optimize_posegraph import optimize_posegraph_for_fragment

from initialize_config import initialize_config, dataset_loader

# ------------------------------ test my data ---------------------------
config = dataset_loader("test")
# -----------------------------------------------------------------------

# check opencv python package
with_opencv = initialize_opencv()
if with_opencv:
    from opencv_pose_estimation import pose_estimation

# ==================== Register RGBD image pairs ===========================
def register_one_rgbd_pair(s, t, color_files, depth_files, intrinsic,
                           with_opencv, config):
    source_rgbd_image = read_rgbd_image(color_files[s], depth_files[s], True,
                                        config)
    target_rgbd_image = read_rgbd_image(color_files[t], depth_files[t], True,
                                        config)

    option = o3d.pipelines.odometry.OdometryOption()
    # ----------------------------------------------------------------------
    option.depth_diff_max = config["depth_diff_max"]      # 0.16.0版本
    # option.max_depth_diff= config["depth_diff_max"]     # 这是旧版本的api

    # ----------------------------------------------------------------------
    if abs(s - t) != 1:   # 非相邻帧 的匹配
        if with_opencv:
            success_5pt, odo_init = pose_estimation(source_rgbd_image,
                                                    target_rgbd_image,
                                                    intrinsic, False)
            if success_5pt:
                [success, trans, info
                ] = o3d.pipelines.odometry.compute_rgbd_odometry(
                    source_rgbd_image, target_rgbd_image, intrinsic, odo_init,
                    o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(),
                    option)
                return [success, trans, info]
        return [False, np.identity(4), np.identity(6)]
    else:
        # 相邻帧的匹配
        odo_init = np.identity(4)
        [success, trans, info] = o3d.pipelines.odometry.compute_rgbd_odometry(
            source_rgbd_image, target_rgbd_image, intrinsic, odo_init,
            o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm(), option)
        return [success, trans, info]


# ========================= Muitiway registration ===============================
def make_posegraph_for_fragment(path_dataset, sid, eid, color_files,
                                depth_files, fragment_id, n_fragments,
                                intrinsic, with_opencv, config):

    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error) # 设置debug模式级别

    pose_graph = o3d.pipelines.registration.PoseGraph()
    trans_odometry = np.identity(4)                          # 4*4的单位矩阵，初始化变换矩阵
    pose_graph.nodes.append(
        o3d.pipelines.registration.PoseGraphNode(trans_odometry))

    for s in range(sid, eid):
        for t in range(s + 1, eid):
            # odometry
            if t == s + 1:
                print(
                    "Fragment %03d / %03d :: RGBD matching between frame : %d and %d"
                    % (fragment_id, n_fragments - 1, s, t))  # 打印：Fragment 000 / 000 :: matching 0 and 1
                [success, trans,
                 info] = register_one_rgbd_pair(s, t, color_files, depth_files,
                                                intrinsic, with_opencv, config)
                '''
                运用视觉里程计（VO，visual odometry）方法, 它是指 通过某个算法根据前后两张图片求出当前时刻内相机位置和姿态相对上个时刻相机位置和姿态的变化。                                                                  
                '''
                trans_odometry = np.dot(trans, trans_odometry)       # 矩阵的相乘
                trans_odometry_inv = np.linalg.inv(trans_odometry)   # 求矩阵（trans_odometry）的逆
                pose_graph.nodes.append(
                    o3d.pipelines.registration.PoseGraphNode(
                        trans_odometry_inv))
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(s - sid,
                                                             t - sid,
                                                             trans,
                                                             info,
                                                             uncertain=False))

            # keyframe loop closure                             # 关键帧 闭环
            if s % config['n_keyframes_per_n_frame'] == 0 \
                    and t % config['n_keyframes_per_n_frame'] == 0:
                print(
                    "Fragment %03d / %03d :: RGBD matching between frame : %d and %d"
                    % (fragment_id, n_fragments - 1, s, t))
                [success, trans,
                 info] = register_one_rgbd_pair(s, t, color_files, depth_files,
                                                intrinsic, with_opencv, config)
                if success:
                    pose_graph.edges.append(
                        o3d.pipelines.registration.PoseGraphEdge(
                            s - sid, t - sid, trans, info, uncertain=True))
    o3d.io.write_pose_graph(
        join(path_dataset, config["template_fragment_posegraph"] % fragment_id),
        pose_graph)

# =========================== Make a fragment ============================
def integrate_rgb_frames_for_fragment(color_files, depth_files, fragment_id,
                                      n_fragments, pose_graph_name, intrinsic,
                                      config):
    pose_graph = o3d.io.read_pose_graph(pose_graph_name)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(                                  # TSDF空间融合（TSDF volume integration）
        voxel_length=config["tsdf_cubic_size"] / 512.0,
        sdf_trunc=0.04,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)

    '''
    ScalableTSDFVolume有几个参数。voxel_length = 4.0 / 512.0表示TSDF空间中单个体素尺度是 4.0 m /512.0 = 7.8125 mm
    减小这个值会得到高分辨率的TSDF空间，但是整合结果容易受到深度噪声的影响。
    当sdf_trunc = 0.04 指定符号距离函数（signed distance function ，SDF）的截断值。
    当color_type = TSDFVolumeColorType.RGB8时，8位的RGB颜色也被整合作为TSDF空间的一部分。
    浮点类型强度也能够通过color_type = TSDFVolumeColorType.Gray32和convert_rgb_to_intensity = True被整合在一起.颜色整合的灵感来自PCL.
    '''

    for i in range(len(pose_graph.nodes)):
        i_abs = fragment_id * config['n_frames_per_fragment'] + i
        print(
            "Fragment %03d / %03d :: integrate rgbd frame %d (%d of %d)." %
            (fragment_id, n_fragments - 1, i_abs, i + 1, len(pose_graph.nodes)))
        rgbd = read_rgbd_image(color_files[i_abs], depth_files[i_abs], False,
                               config)
        pose = pose_graph.nodes[i].pose
        volume.integrate(rgbd, intrinsic, np.linalg.inv(pose))
    # 抽取网格
    # 使用 [LorensenAndCline1987]中提出的marching cubes 算法进行网格绘制.
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    # 注意：TSDF空间就像3D空间中的加权平均过滤器.如果有更多的帧被整合,那么空间就会产生更加平滑的网格.
    return mesh


def make_pointcloud_for_fragment(path_dataset, color_files, depth_files,
                                 fragment_id, n_fragments, intrinsic, config):
    mesh = integrate_rgb_frames_for_fragment(
        color_files, depth_files, fragment_id, n_fragments,
        join(path_dataset,
             config["template_fragment_posegraph_optimized"] % fragment_id),
        intrinsic, config)
    # 三角形网格（mesh）包含905465个点和1734804个三角形。
    pcd = o3d.geometry.PointCloud()
    pcd.points = mesh.vertices
    pcd.colors = mesh.vertex_colors
    pcd_name = join(path_dataset,
                    config["template_fragment_pointcloud"] % fragment_id)
    o3d.io.write_point_cloud(pcd_name, pcd, False, True)


def process_single_fragment(fragment_id, color_files, depth_files, n_files,
                            n_fragments, config):
    if config["path_intrinsic"]:
        intrinsic = o3d.io.read_pinhole_camera_intrinsic(         # 读取相机的config["path_intrinsic"]（json文件）作为相机内参
            config["path_intrinsic"])
    else:
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault)
    # 以上是读取相机的内参而已，

    sid = fragment_id * config['n_frames_per_fragment']          # fragment_id * 100   --> 0, 100, 200
    eid = min(sid + config['n_frames_per_fragment'], n_files)    # min(sid + 100, 3000)

    # multiway registration
    make_posegraph_for_fragment(config["path_dataset"], sid, eid, color_files,
                                depth_files, fragment_id, n_fragments,
                                intrinsic, with_opencv, config)

    optimize_posegraph_for_fragment(config["path_dataset"], fragment_id, config)
    make_pointcloud_for_fragment(config["path_dataset"], color_files,
                                 depth_files, fragment_id, n_fragments,
                                 intrinsic, config)

# =============================== Batch processing =============================
def run(config):
    print("making fragments from RGBD sequence.")
    make_clean_folder(join(config["path_dataset"], config["folder_fragment"]))
    # config["path_dataset"] -->'C:\Users\30628\Desktop\recon\dataset'
    # config["folder_fragment"] --> 'fragments/'

    [color_files, depth_files] = get_rgbd_file_lists(config["path_dataset"]) # 返回的color_files和depth_files是列表
    n_files = len(color_files)   # n_files: 3000
    n_fragments = int(           # n_fragments: 30
        math.ceil(float(n_files) / config['n_frames_per_fragment']))  # n_frames_per_fragment: 100   --> 3000 / 100 ，在initialize_config中设置


    # 多线程操作，debug时先注释
    if config["python_multi_threading"] is True:   # default = True
        from joblib import Parallel, delayed
        import multiprocessing
        import subprocess
        MAX_THREAD = min(multiprocessing.cpu_count(), n_fragments)      # MAX_THREAD: 16 ,(cpu的核数-16，片段-30)
        Parallel(n_jobs=MAX_THREAD)(delayed(process_single_fragment)(
            fragment_id, color_files, depth_files, n_files, n_fragments, config) # （fragment_id=0~29， color_file=0001.png， depth_file=000001.png， n_files=30，config={}）
                                    for fragment_id in range(n_fragments))
    else:
        for fragment_id in range(n_fragments):
            process_single_fragment(fragment_id, color_files, depth_files,
                                    n_files, n_fragments, config)                                


    for fragment_id in range(n_fragments):
        # 每次处理100对图片，共产生30个 fragment
        process_single_fragment(fragment_id, color_files, depth_files, n_files, n_fragments, config)

if __name__ == "__main__":
    run(config)
