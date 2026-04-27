
import numpy as np
import open3d as o3d
import os, sys
import time
import torch

pyexample_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(pyexample_path)

from open3d_example import join, get_file_list, make_clean_folder, draw_registration_result

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from optimize_posegraph import optimize_posegraph_for_scene
from refine_registration import multiscale_icp

from initialize_config import initialize_config, dataset_loader
config = dataset_loader("test")


# ---------------------------------------------------------------------------------------------------
time001 = time.time()

from pointnet.model import PointLK, PointNet_features # +++++++++++++++++++++++++++++ 待修改，输出要一致line51

ptnet = PointNet_features(emb_dims= 1024, symfn= "max")
model = PointLK(ptnet=ptnet)

model.load_state_dict(torch.load('pretrained/best_model.t7', map_location='cpu'))
model.to('cuda:0')

time002 = time.time()

time012 = time002 - time001

# ----------------------------------------------------------------------------------------------------
import random


# 点云随机下采样，第一个参数为输入点云，第二个参数为采样点个数
def random_down_sample(cloud, sample_points):
    A = np.asarray(cloud.points)
    sampleA = random.sample(range(A.shape[0]), sample_points)
    sampled_cloud = cloud.select_by_index(sampleA)
    return sampled_cloud


def preprocess_point_cloud(pcd, config):
    '''
    点云数据预处理，降采样 & fhfp特征
    '''
    voxel_size = config["voxel_size"] / 4
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.0,
                                             max_nn=30))
    # pcd_down = random_down_sample(pcd_down, 2048)
    pcd_down = random_down_sample(pcd_down, 8192)


    # pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
    #     pcd_down,
    #     o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5.0,
    #                                          max_nn=100))
    return pcd_down

def compute_initial_registration_with_pointnet(s, t, source_down, target_down,
                                               path_dataset, config):
    if t == s + 1:  # odometry case
        print("Using RGBD odometry")
        pose_graph_frag = o3d.io.read_pose_graph(
            join(path_dataset,
                 config["template_fragment_posegraph_optimized"] % s))
        n_nodes = len(pose_graph_frag.nodes)
        transformation_init = np.linalg.inv(pose_graph_frag.nodes[n_nodes - 1].pose)
        (transformation, information) = multiscale_icp(source_down, target_down,
                [config["voxel_size"]], [50], config, transformation_init)
        # source_down = np.asanyarray(source_down.points)
        # source_down = torch.from_numpy(source_down)
        # source_down = torch.unsqueeze(source_down, 0)
        # source_down = source_down.to("cuda:0")
        # source_down = source_down.to(torch.float32)
        #
        # target_down = np.asanyarray(target_down.points)
        # target_down = torch.from_numpy(target_down)
        # target_down = torch.unsqueeze(target_down, 0)
        # target_down = target_down.to("cuda:0")
        # target_down = target_down.to(torch.float32)
        #
        # (success, transformation, information) = model(source_down, target_down)   # ++++++++++++++++++++++ 已修改


    else:  # loop closure case

        # 首先把点云数据转化为numpy格式
        # ------------------ 适配pointnetlk数据格式 -----------------------
        source_down = np.asanyarray(source_down.points)
        source_down = torch.from_numpy(source_down)
        source_down = torch.unsqueeze(source_down, 0)
        source_down = source_down.to("cuda:0")
        source_down = source_down.to(torch.float32)

        target_down = np.asanyarray(target_down.points)
        target_down = torch.from_numpy(target_down)
        target_down = torch.unsqueeze(target_down, 0)
        target_down = target_down.to("cuda:0")
        target_down = target_down.to(torch.float32)


        # ---------------------------------------------------------------
        time003 = time.time()
        (success, transformation, information) = model(source_down, target_down)   # ++++++++++++++++++++++ 已修改
        # (success, transformation, information) = model(target_down, source_down)  # ++++++++++++++++++++++ 已修改
        time004 = time.time()
        time034 = time004 - time003
        print("++++++++++++++++++++++++++++++++++++++++++ pointnetlk配准时间 +++++++++++++++++++++++++++++++++++++++++++ ")
        print(time034)
        # --> 返回result, 其中的配准矩阵结果 = result['est_T']

        if not success:
            print("No reasonable solution. Skip this pair")
            return (False, np.identity(4), np.zeros((6, 6)))
    print(transformation)

    return (True, transformation, information)


def update_posegraph_for_scene(s, t, transformation, information, odometry,
                               pose_graph):
    '''
    配准得到的位姿矩阵，添加到 posegraph 这个框架中
    即：求得的 odometry edges，loop closure edges，添加到 pose graph 中
    '''
    if t == s + 1:  # odometry case
        odometry = np.dot(transformation, odometry)
        odometry_inv = np.linalg.inv(odometry)
        pose_graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(odometry_inv))
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(s,
                                                     t,
                                                     transformation,
                                                     information,
                                                     uncertain=False))
    else:  # loop closure case
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(s,
                                                     t,
                                                     transformation,
                                                     information,
                                                     uncertain=True))
    return (odometry, pose_graph)


def register_point_cloud_pair(ply_file_names, s, t, config):
    print("reading %s ..." % ply_file_names[s])
    source = o3d.io.read_point_cloud(ply_file_names[s])
    print("reading %s ..." % ply_file_names[t])
    target = o3d.io.read_point_cloud(ply_file_names[t])

    # ======================================= 开始点云的配准 ==========================================

    source_down = preprocess_point_cloud(source, config)  # fpfh特征提取
    target_down = preprocess_point_cloud(target, config)

    # compute_initial_registration, 包含 muti-icp 和 register_point_cloud_fpfh
    # multi-icp（求解odometry edges） 和 直接使用 fpfh特征 进行匹配（求解 loop closure edges，可选的有 fgr 或者 ransac ）

    (success, transformation, information) = \
        compute_initial_registration_with_pointnet(
            s, t, source_down, target_down, config["path_dataset"], config)  # +++++++++++++++++++++ 修改


    # ============================= 配准结束，需要用RPMNet替代 以上 传统配准 ================================

    if t != s + 1 and not success:
        return (False, np.identity(4), np.identity(6))

    print(transformation)     # 配准矩阵
    # print(information)      # information matrix，信息矩阵

    return (True, transformation, information)


# other types instead of class?
class matching_result:

    def __init__(self, s, t):
        self.s = s
        self.t = t
        self.success = False
        self.transformation = np.identity(4)
        self.infomation = np.identity(6)


def make_posegraph_for_scene(ply_file_names, config):
    pose_graph = o3d.pipelines.registration.PoseGraph()
    odometry = np.identity(4)
    pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(odometry))

    n_files = len(ply_file_names)
    matching_results = {}
    for s in range(n_files):
        for t in range(s + 1, n_files):
            matching_results[s * n_files + t] = matching_result(s, t)


    for r in matching_results:         # 节点为5，则10次配准。公式：节点：N ，循环次数：求和(N-2)
        (matching_results[r].success, matching_results[r].transformation,
         matching_results[r].information) = \
            register_point_cloud_pair(ply_file_names,
                                      matching_results[r].s, matching_results[r].t, config)

    # 把上述生成的edges写入到pose graph
    for r in matching_results:
        if matching_results[r].success:
            (odometry, pose_graph) = update_posegraph_for_scene(
                matching_results[r].s, matching_results[r].t,
                matching_results[r].transformation,
                matching_results[r].information, odometry, pose_graph)
    o3d.io.write_pose_graph(
        join(config["path_dataset"], config["template_global_posegraph"]),
        pose_graph)

def run(config):
    print("register fragments.")
    ply_file_names = get_file_list(
        join(config["path_dataset"], config["folder_fragment"]), ".ply")  # D:\\ACode\\recon\\img\\fragments/fragment_000.ply
    make_clean_folder(join(config["path_dataset"], config["folder_scene"]))
    make_posegraph_for_scene(ply_file_names, config)
    optimize_posegraph_for_scene(config["path_dataset"], config)
    print("-------------------------------------------------------------------------------------------------------------------------------")
    print(time012)
    print("-------------------------------------------------------------------------------------------------------------------------------")
if __name__ == "__main__":
    run(config)