import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np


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

    def forward(self, x, edge_index, batch, edge_attr=None):
        x = self.gnn(x, edge_index, edge_attr)
        return x


def triples_to_adjacency_matrix(triples, num_nodes, directed=False):
    adj_matrix = np.zeros((num_nodes, num_nodes))

    for i in range(triples.shape[1]):
        node1 = triples[0, i].item()  # 获取节点1
        node2 = triples[1, i].item()  # 获取节点2

        adj_matrix[node1][node2] = 1

    I_matrix = np.eye(num_nodes)  # 生成单位矩阵
    adj_matrix += I_matrix/2
    return torch.tensor(adj_matrix)


def info_nce_loss(node_embeddings, adj_matrix, temperature=1):
    """
    使用InfoNCE对比损失，使相邻节点的embedding更相似
    :param node_embeddings: 节点的embedding矩阵, shape = (num_nodes, embedding_dim)
    :param adj_matrix: 邻接矩阵, shape = (num_nodes, num_nodes)
    :param temperature: 温度参数，用于控制相似性分布的平滑程度
    :return: InfoNCE损失
    """
    num_nodes = node_embeddings.shape[0]

    # 计算节点的相似性矩阵（点积相似度）
    similarity_matrix = torch.mm(node_embeddings, node_embeddings.T) / temperature

    # 使用掩码矩阵提取正样本（邻接矩阵中有边的节点对）
    positive_mask = adj_matrix.clone().float()  # 有边的节点对作为正样本

    # 构造 InfoNCE 损失
    # 正样本分子：选择有边的节点对的相似性，取log
    pos_sim = similarity_matrix * positive_mask
    pos_loss = torch.logsumexp(pos_sim, dim=1)

    # 全部节点对（包含负样本和正样本）的分母
    all_sim = torch.logsumexp(similarity_matrix, dim=1)

    # InfoNCE 损失公式
    info_nce_loss = -(pos_loss - all_sim).mean()
    return info_nce_loss


from prepare_data_old import MoleculePretrainDataset, mol_frag_collate
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.optim import AdamW
from torch_scatter import scatter
from torch.nn import CrossEntropyLoss, L1Loss
from tqdm import tqdm
from info_nce import InfoNCE

import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predictive pretraining')
    parser.add_argument('--root', type=str, default='chem_dataset/',
                        help='root for preparing and loading pretraining data.')
    parser.add_argument('--device', type=int, default=4, help='gpu id.')
    parser.add_argument('--epoch', type=int, default=100, help='number of training epochs.')
    parser.add_argument('--batchsize', type=int, default=1024, help='batch size.')
    parser.add_argument('--dim', type=int, default=300, help='number of hidden dimensions.')
    parser.add_argument('--lr', type=float, default=0.01, help='learning rate.')
    parser.add_argument('--mol_layers', type=int, default=3, help='number of mol gnn layers.')
    parser.add_argument('--frag_layers', type=int, default=2, help='number of frag gnn layers.')
    parser.add_argument('--alpha', type=float, default=0.4, help='weight hyperparameter.')
    parser.add_argument('--save_path', type=str, default='Model', help='path to save pretrained models.')
    args = parser.parse_args()

    dataset = MoleculePretrainDataset(root=args.root)

    loader = DataLoader(dataset, batch_size=args.batchsize, collate_fn=mol_frag_collate, shuffle=True)

    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    prop = args.alpha

    soure_model = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)
    target_model = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)

    soure_model.to(device)
    target_model.to(device)

    optimizer = AdamW(list(soure_model.parameters())+list(target_model.parameters()),
                      lr=args.lr)
    scheduler = ReduceLROnPlateau(optimizer,
                                   patience=5)

    # optimizer1 = AdamW(list(soure_model.parameters()),
    #                   lr=args.lr)
    # optimizer2 = AdamW(list(target_model.parameters()),
    #                   lr=args.lr)
    # scheduler1 = ReduceLROnPlateau(optimizer1,
    #                               patience=5)
    # scheduler2 = ReduceLROnPlateau(optimizer2,
    #                               patience=5)

    for epoch in range(args.epoch):

        print("EPOCH ", epoch)

        soure_model.train()
        target_model.train()

        cum_loss = 0

        for step, batch in enumerate(tqdm(loader, desc="Train")):

            batch = batch.to(device)

            soure_embedding = soure_model(batch.x, batch.edge_index, batch.node_batch, batch.edge_attr)
            target_embedding = target_model(batch.x, batch.edge_index, batch.node_batch, batch.edge_attr)

            loss = 0

            unique_labels = range(len(batch.cumsum_node))
            mol_soure_emb = {label: soure_embedding[batch.node_batch == label] for label in unique_labels}
            mol_target_emb = {label: target_embedding[batch.node_batch == label] for label in unique_labels}
            mol_adj = {label: batch.edge_index[:, batch.edge_batch == label] - batch.cumsum_node[label] for label in
                       unique_labels}
            for mol in range(len(batch.cumsum_node)):
                mol_soure_x = mol_soure_emb[mol]
                mol_target_x = mol_target_emb[mol]
                mol_soure_x_norm = F.normalize(mol_soure_x, p=2, dim=1)
                mol_target_x_norm = F.normalize(mol_target_x, p=2, dim=1)
                mol_smi = torch.sigmoid(torch.matmul(mol_soure_x_norm, mol_target_x_norm.T))

                mol_a = mol_adj[mol]
                mol_matrix = triples_to_adjacency_matrix(mol_a, batch.node_batch_size[mol]).to(device).float()

                loss += F.binary_cross_entropy(mol_smi.view(-1), mol_matrix.view(-1))

            loss /= args.batchsize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            cum_loss += float(loss.cpu().item())
        scheduler.step(cum_loss)
        print("LOSS ", cum_loss / step)
        if (epoch + 1) % 10 == 0:
            save_path = args.save_path + '/Two{}_L2{}.pth'.format(args.mol_layers, epoch + 1)
            torch.save({
                'soure_gnn': soure_model.gnn.state_dict(),
                'target_gnn': target_model.gnn.state_dict(),
            }, save_path)

