import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import networkx as nx

class GINConv(MessagePassing):
    """
    Extension of GIN aggregation to incorporate edge information by concatenation.
    Args:
        emb_dim (int): dimensionality of embeddings for nodes and edges.
        embed_input (bool): whether to embed input or not.

    See https://arxiv.org/abs/1810.00826
    """

    def __init__(self, emb_dim, aggr="add"):
        super(GINConv, self).__init__()
        # multi-layer perceptron
        self.mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2 * emb_dim), torch.nn.ReLU(),
                                       torch.nn.Linear(2 * emb_dim, emb_dim))
        self.edge_embedding1 = torch.nn.Embedding(5, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(3, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr):
        # add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))

        if edge_attr != None:
            # add features corresponding to self-loop edges.
            self_loop_attr = torch.zeros(x.size(0), 2)
            self_loop_attr[:, 0] = 4  # bond type for self-loop edge
            self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
            edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)

            edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        else:
            edge_embeddings = torch.zeros((edge_index[0].shape[1], x.shape[-1])).to(x.device)

        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class GIN(torch.nn.Module):
    """

    Args:
        num_layer (int): the number of GNN layers
        emb_dim (int): dimensionality of embeddings
        JK (str): last, concat, max or sum.
        max_pool_layer (int): the layer from which we use max pool rather than add pool for neighbor aggregation
        drop_ratio (float): dropout rate
        gnn_type: gin, gcn, graphsage, gat
    Output:
        node representations
    """

    def __init__(self, num_layer, emb_dim, drop_ratio=0, atom=True):
        super(GIN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        if atom:
            self.x_embedding1 = torch.nn.Embedding(120, emb_dim)
            self.x_embedding2 = torch.nn.Embedding(3, emb_dim)

            torch.nn.init.xavier_uniform_(self.x_embedding1.weight.data)
            torch.nn.init.xavier_uniform_(self.x_embedding2.weight.data)
        else:
            self.embedding = nn.Embedding(908, emb_dim)

        self.atom = atom

        ###List of MLPs
        self.gnns = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.gnns.append(GINConv(emb_dim))

        ###List of batchnorms
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

    # def forward(self, x, edge_index, edge_attr):
    def forward(self, *argv):
        if len(argv) == 3:
            x, edge_index, edge_attr = argv[0], argv[1], argv[2]
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        else:
            raise ValueError("unmatched number of arguments.")

        if self.atom:
            x = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        else:
            x = self.embedding(x)

        h_list = [x]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            # h = F.dropout(F.relu(h), self.drop_ratio, training = self.training)
            if layer == self.num_layer - 1:
                # remove relu for the last layer
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)

        ### Different implementations of Jk-concat
        node_representation = h_list[-1]

        return node_representation


class MolEmbedding(torch.nn.Module):
    def __init__(self,
                 emb_dim=300,
                 num_gnn_layers=5,
                 dropout=0.0):
        super(MolEmbedding, self).__init__()

        self.gnn = GIN(num_layer=num_gnn_layers,
                       emb_dim=emb_dim,
                       drop_ratio=dropout,
                       atom=True)

        self.pool = global_mean_pool

    def forward(self, x, edge_index,  edge_attr=None):
        x = self.gnn(x, edge_index, edge_attr)
        return x


def triples_to_adjacency_matrix(triples, num_nodes, directed=False):
    adj_matrix = np.zeros((num_nodes, num_nodes))

    for i in range(triples.shape[1]):
        node1 = triples[0, i].item()  # 获取节点1
        node2 = triples[1, i].item()  # 获取节点2

        adj_matrix[node1][node2] = 1

    I_matrix = np.eye(num_nodes)  # 生成单位矩阵
    adj_matrix += I_matrix
    return torch.tensor(adj_matrix)





class TensorFrequencyTracker:
    def __init__(self):
        self.tensor_dict = {}  # 用于保存 tensor 和其频率

    def add_tensor(self, new_tensor):
        # 将 tensor 转换为元组以便于哈希
        tensor_tuple = tuple(new_tensor.tolist())

        if tensor_tuple in self.tensor_dict:
            # 如果 tensor 已存在，增加其频率
            self.tensor_dict[tensor_tuple] += 1
        else:
            # 如果 tensor 不存在，添加到字典中并初始化频率为 1
            self.tensor_dict[tensor_tuple] = 1

    def get_frequencies(self):
        return self.tensor_dict

def extract_connected_subgraphs(subgraph_adjs,subgraph_features,
                                adj_matrix, node_features, smi_matrix,
                                device, threshold=0.8, large_subgraph_threshold=10):
    # smi_uni = F.softmax(smi_matrix, dim=-1) * smi_matrix.shape[0]
    mol_new_adj = torch.where((adj_matrix * smi_matrix) >= threshold, torch.tensor(1.0, device=device),
                              torch.tensor(0.0, device=device))
    num_nodes = mol_new_adj.shape[0]
    G = nx.Graph()

    # 添加节点和带标签的边
    for i in range(num_nodes):
        for j in range(i, num_nodes):
            if mol_new_adj[i, j] != 0:  # 有边
                G.add_edge(i, j)

    # 遍历连通子图
    for subgraph in nx.connected_components(G):
        # 获取当前子图的节点索引
        sub_nodes = list(subgraph)
        sub_nodes.sort()  # 排序确保一致性

        # 检查子图大小
        if len(sub_nodes) > large_subgraph_threshold and threshold<0.6:
            subgraph_adjs, subgraph_features = extract_connected_subgraphs(subgraph_adjs,subgraph_features,adj_matrix[np.ix_(sub_nodes, sub_nodes)], node_features[sub_nodes,:],
                                                                           smi_matrix[np.ix_(sub_nodes, sub_nodes)], device, threshold+0.01, large_subgraph_threshold+1)
        else:
            # 如果子图大小小于等于10，直接使用原始的子图邻接矩阵和节点特征
            sub_adj = mol_new_adj[np.ix_(sub_nodes, sub_nodes)]
            sub_feat = node_features[sub_nodes]

            # 将子图的邻接矩阵和特征矩阵保存到列表中
            subgraph_adjs.append(sub_adj)
            subgraph_features.append(sub_feat)

    return subgraph_adjs, subgraph_features

def adjacency_matrix_to_edges(adj_matrix):
    edges = []
    # 获取邻接矩阵的形状
    num_nodes = adj_matrix.shape[0]

    # 遍历邻接矩阵
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adj_matrix[i, j] == 1:  # 检查是否有边
                edges.append((i, j))  # 添加边的二元组

    return torch.tensor(edges)

from prepare_data_old import MoleculePretrainDataset, mol_frag_collate
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predictive pretraining')
    parser.add_argument('--root', type=str, default='chem_dataset/',
                        help='root for preparing and loading pretraining data.')
    parser.add_argument('--device', type=int, default=0, help='gpu id.')
    parser.add_argument('--epoch', type=int, default=100, help='number of training epochs.')
    parser.add_argument('--batchsize', type=int, default=256, help='batch size.')
    parser.add_argument('--dim', type=int, default=300, help='number of hidden dimensions.')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate.')
    parser.add_argument('--mol_layers', type=int, default=3, help='number of mol gnn layers.')
    parser.add_argument('--frag_layers', type=int, default=2, help='number of frag gnn layers.')
    parser.add_argument('--alpha', type=float, default=0.4, help='weight hyperparameter.')
    parser.add_argument('--save_path', type=str, default='Model/Second_10.pth', help='path to save pretrained models.')
    args = parser.parse_args()

    dataset = MoleculePretrainDataset(root=args.root)

    loader = DataLoader(dataset, batch_size=args.batchsize, collate_fn=mol_frag_collate, shuffle=True)

    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    prop = args.alpha

    mol_model_source = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)
    mol_model_target = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)

    check_points = torch.load(args.save_path, map_location=device)

    mol_model_source.gnn.load_state_dict(check_points['mol_gnn_source'])
    mol_model_target.gnn.load_state_dict(check_points['mol_gnn_target'])

    mol_model_source.to(device)
    mol_model_target.to(device)

    dataset = MoleculePretrainDataset(root=args.root)

    tracker = TensorFrequencyTracker()
    mol_num = 0
    motif_num = 0
    for data in dataset:
        data.to(device)
        mol_num+=1
        mol_embedding_source = mol_model_source(data.x,data.edge_index,data.edge_attr)
        mol_embedding_target = mol_model_target(data.x,data.edge_index,data.edge_attr)
        mol_smi = F.cosine_similarity(mol_embedding_source.unsqueeze(1),
                                             mol_embedding_target.unsqueeze(0),
                                             dim=2)
        mol_smi = mol_smi + torch.eye(mol_smi.shape[0]).to(device)
        mol_adj = triples_to_adjacency_matrix(data.edge_index,data.x.shape[0]).to(device)

        subgraph_adjs = []
        subgraph_features = []
        mol_smi = (mol_smi +1)/2
        motifs = extract_connected_subgraphs(subgraph_adjs, subgraph_features, mol_adj, data.x, mol_smi, device, 0.5,
                                             8)
        for idx in range(len(motifs[0])):
            print(motifs[0][idx].shape[0])
            if motifs[0][idx].shape[0]==1:
                motifs[1][idx][0][1] = 0
                motif_uni_embedding = torch.mean(motifs[1][idx].float(), dim=0)
                motif_num+=1
                tracker.add_tensor(motif_uni_embedding)
            else:
                motif_a = motifs[0][idx]
                motif_x = motifs[1][idx]
                motif_edge = adjacency_matrix_to_edges(motif_a).to(device)
                motif_embedding = mol_model_source(motif_x,motif_edge.T)
                motif_uni_embedding = torch.mean(motif_embedding,dim=0)
                motif_num+=1
                tracker.add_tensor(motif_uni_embedding)
    frequencies = tracker.get_frequencies()
    print(frequencies)

    print()

