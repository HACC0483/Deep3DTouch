import torch
import torch.nn as nn
import open3d as o3d
import numpy as np
import potpourri3d as pp3d
from scipy.signal import savgol_filter

#PointNet
class PointNetEncoder(nn.Module):
    #调用样例
    #model = PointNetEncoder(out_channels=1024)
    #output = model(input) #input[T, 400, 3],output[T, 1024]

    def __init__(self, out_channels=1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU()
        )
        
        self.final_projection = nn.Linear(256, out_channels)

    def forward(self, x):
        x = self.mlp(x)
        x = torch.max(x, 1)[0]
        x = self.final_projection(x)
        return x



#SpinNet
class SpinNetEncoder(nn.Module):
    #调用样例
    #model = SpinNetEncoder()
    #output = model(input) #input[T, N, 3],output[T, 32]
    def __init__(self):
        super(SpinNetEncoder, self).__init__()
        self.input_dim = 6  # 原始坐标(3) + 新增特征(3)

        # 修改后的MLP，支持2D输入
        self.mlp = nn.Sequential(
            nn.Conv1d(self.input_dim, 64, 1),  # 使用Conv1d处理点云数据
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 32, 1)  # 输出每个点的32维特征
        )
        
    def forward(self, x):
        B, N, _ = x.shape
        
        rho = torch.sqrt(x[:, :, 0]**2 + x[:, :, 1]**2 + 1e-8)
        phi = torch.atan2(x[:, :, 1], x[:, :, 0])
        
        # 构建扩展特征 [B, N, 6]
        x_ext = torch.cat([
            x,  # 原始坐标 [B, N, 3]
            rho.unsqueeze(-1),  # 半径 [B, N, 1]
            torch.sin(phi).unsqueeze(-1),  # sin(phi) [B, N, 1]
            torch.cos(phi).unsqueeze(-1)   # cos(phi) [B, N, 1]
        ], dim=-1)
        
        x_ext = x_ext.transpose(1, 2)
        
        x_feat = self.mlp(x_ext)
        
        out = torch.max(x_feat, dim=2)[0]
        
        return out



#FCGF
class SparseResBlock(nn.Module):
    """FCGF 的核心残差块：模拟 3D 稀疏卷积的局部特征聚合"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        # 当输入输出维度不一致或有步长时，匹配维度
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)

class FCGFEncoder(nn.Module):
    #调用样例
    #model = FCGFEncoder()
    #output = model(input) #input[T, 400, 3],output[T, 32]
    def __init__(self, in_channels=3, out_channels=32):

        super().__init__()
        
        # 1. 初始流形卷积映射 (B, 3, 400) -> (B, 64, 400)
        self.head = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # 2. ResNet 骨架 (FCGF 的主要特征提取层)
        self.layer1 = SparseResBlock(64, 128)
        self.layer2 = SparseResBlock(128, 256)
        self.layer3 = SparseResBlock(256, 128)
        
        # 3. 最终投影层: 压缩到标准的 32 维
        self.final_projection = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, out_channels, kernel_size=1)
        )

    def forward(self, x):

        x = x.transpose(1, 2)
        
        x = self.head(x)        # [B, 64, 400]
        x = self.layer1(x)      # [B, 128, 400]
        x = self.layer2(x)      # [B, 256, 400]
        x = self.layer3(x)      # [B, 128, 400]
        
        x = self.final_projection(x) # [B, 32, 400]
        
        out = torch.max(x, dim=2)[0] # [B, 32]
        
        return out



#FPFH
class FPFHEncoder:
    #调用样例
    #model = FPFHEncoder()
    #output = model(input) #input[T, 400, 3],output[T, 33]
    def __init__(self, radius=0.05, max_nn=100):
        self.radius = radius
        self.max_nn = max_nn

    def __call__(self, x):
        device = x.device
        B, N, _ = x.shape
        x_np = x.detach().cpu().numpy()
        
        batch_features = []
        
        for i in range(B):
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(x_np[i])
            
            pcd.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=self.radius * 2, max_nn=30)
            )
            
            # 3. 计算 FPFH 特征
            fpfh = o3d.pipelines.registration.compute_fpfh_feature(
                pcd,
                o3d.geometry.KDTreeSearchParamHybrid(radius=self.radius, max_nn=self.max_nn)
            )
            
            feat = np.asarray(fpfh.data).T 
            
            global_feat = np.mean(feat, axis=0) 
            batch_features.append(global_feat)
            
        out = torch.from_numpy(np.stack(batch_features)).float().to(device)
        return out



#delay1
class Delay1Encoder:
    #调用样例
    #moodel = Delay1Encoder()
    #output = model(input) #input[T, 400, 3],output[T, 400, 3]
    def __init__(self):
        pass
    
    def __call__(self, x):
        diff = torch.zeros_like(x)
        diff[1:] = x[1:] - x[:-1]
        return diff



#delay2
class Delay2Encoder:
    #调用样例
    #moodel = Delay2Encoder()
    #output = model(input) #input[T, 400, 3],output[T, 400, 3]
    def __init__(self):
        pass
    
    def __call__(self, x):
        diff = torch.zeros_like(x)
        diff[2:] = x[2:] - x[:-2]
        return diff



#delay0
class Delay0Encoder:
    #调用样例
    #moodel = Delay0Encoder()
    #output = model(input) #input[T, 400, 3],output[T, 400, 3]
    def __init__(self):
        pass
    
    def __call__(self, x):
        diff = torch.zeros_like(x)
        diff[:] = x - x[0]
        return diff



#origin
class OriginEncoder:
    #调用样例
    #moodel = OriginEncoder()
    #output = model(input) #input[T, 400, C],output[T, 400C]
    def __init__(self):
        pass
    
    def __call__(self, x):
        x = x.flatten(1)
        return x



#LBO
class LBOEncoder:
    #调用样例
    #model = LBOEncoder()
    #output = model(input) #input[T, 400, 3],output[T, 32]
    def __init__(self, k=32, smooth=False, window_size=5):
        self.k = k
        self.smooth = smooth
        self.window_size = window_size

    def __call__(self, frames):
        return self.extract_features(frames)

    def _preprocess(self, points):
        return points - np.mean(points, axis=0)

    def extract_features(self, frames):
        T = frames.shape[0]
        feature_matrix = np.zeros((T, self.k))
        
        for t in range(T):
            points = self._preprocess(frames[t])
            
            try:
                evals, _ = pp3d.compute_point_cloud_eigenbasis(points, k=self.k + 1)
                sig = evals[1:]
                
                norm = np.linalg.norm(sig)
                if norm > 1e-7:
                    sig = sig / norm
                
                feature_matrix[t, :] = sig
                
            except Exception as e:
                if t > 0:
                    feature_matrix[t, :] = feature_matrix[t-1, :]
                else:
                    feature_matrix[t, :] = 0
        if self.smooth and T > self.window_size:
            feature_matrix = savgol_filter(feature_matrix, self.window_size, polyorder=2, axis=0)
            
        return feature_matrix
