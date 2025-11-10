import numpy as np
import torch
import torch.nn.functional as f
import copy
from prettytable import PrettyTable
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.cluster import AgglomerativeClustering

# def dynamic_shared_adapter_aggregate(local_weights, idxs_users, datanumber_client, performance_metrics=None):
#     """
#     Aggregate adapter layers dynamically (DSA).
#     local_weights: list of AdapterLearner.state_dict() from each client
#     """
#     total_data_points = sum([datanumber_client[i] for i in idxs_users])
#     w_avg = copy.deepcopy(local_weights[idxs_users[0]])

#     # Adapter layers (text, visual, shared)
#     adapter_keys = [k for k in w_avg.keys() if "adapter" in k]

#     # Compute dynamic weights (default: data-proportional)
#     if performance_metrics:
#         scores = np.array([performance_metrics[i] for i in idxs_users])
#         scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
#         dynamic_weights = scores / scores.sum()
#     else:
#         dynamic_weights = np.array([datanumber_client[i] for i in idxs_users])
#         dynamic_weights = dynamic_weights / dynamic_weights.sum()

#     # Aggregate adapters
#     for key in adapter_keys:
#         w_avg[key] = 0
#         for j, client_idx in enumerate(idxs_users):
#             client_param = local_weights[client_idx][key]
#             if client_param is not None:
#                 w_avg[key] += dynamic_weights[j] * client_param
#     # Non-adapter layers: standard FedAvg
#     for key in w_avg.keys():
#         if key not in adapter_keys:
#             w_avg[key] = sum(
#                 (datanumber_client[i] / total_data_points) * local_weights[i][key] for i in idxs_users
#             )

#     return w_avg


import copy
import torch
import torch.nn.functional as F

def dynamic_shared_adapter_aggregate(
    local_weights, idxs_users, datanumber_client,
    performance_metrics=None,
    similarity_based=False,
    prev_global_weights=None,
    smoothing_alpha=0.9
):
    """
    Dynamic Shared Adapter Aggregation (DSA)
    - local_weights: list of dicts (client state_dicts of adapters)
    - idxs_users: list of participating client indices
    - datanumber_client: list of data points per client
    - performance_metrics: dict {client_idx: metric_value} for weighting
    - similarity_based: whether to use cosine similarity between adapters
    - prev_global_weights: previous global weights for smoothing
    - smoothing_alpha: weight for previous global weights (0–1)
    """

    n_clients = len(idxs_users)
    device = local_weights[0][list(local_weights[0].keys())[0]].device

    # 1️⃣ Identify adapter keys
    adapter_keys = [k for k in local_weights[0].keys() if "adapter" in k or "prompt" in k or "shared" in k]

    # 2️⃣ Compute dynamic weights
    if performance_metrics:
        scores = torch.tensor([performance_metrics[i] for i in idxs_users], dtype=torch.float32)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        dyn_weights = scores / scores.sum()
    else:
        # fallback to data-proportional weights
        data_weights = torch.tensor([datanumber_client[i] for i in idxs_users], dtype=torch.float32)
        dyn_weights = data_weights / data_weights.sum()

    dyn_weights = dyn_weights.to(device)

    # 3️⃣ Optional: similarity-based refinement
    if similarity_based:
        cos_sim = torch.nn.CosineSimilarity(dim=-1)
        for i in range(n_clients):
            for j in range(n_clients):
                sim_score = 0
                count = 0
                for key in adapter_keys:
                    a = local_weights[idxs_users[i]][key].flatten()
                    b = local_weights[idxs_users[j]][key].flatten()
                    sim_score += cos_sim(a, b)
                    count += 1
                sim_score /= count
                dyn_weights[i] = dyn_weights[i] * sim_score
        dyn_weights = dyn_weights / dyn_weights.sum()

    # 4️⃣ Aggregate adapter layers
    w_avg = copy.deepcopy(local_weights[idxs_users[0]])
    for key in adapter_keys:
        w_avg[key] = 0
        for j, client_idx in enumerate(idxs_users):
            param = local_weights[client_idx][key]
            if param is not None:
                w_avg[key] += dyn_weights[j] * param

        # 5️⃣ Smoothing with previous global weights
        if prev_global_weights is not None:
            w_avg[key] = smoothing_alpha * prev_global_weights[key] + (1 - smoothing_alpha) * w_avg[key]

    return w_avg


def average_weights(w,idxs_users,datanumber_client,islist=False):
    """
    Returns the average of the weights.
    """
    total_data_points = sum([datanumber_client[r] for r in idxs_users])
    
    w_avg = copy.deepcopy(w[idxs_users[0]])
    for idx in range(len(idxs_users)):
        fed_avg_freqs = datanumber_client[idxs_users[idx]] / total_data_points
        
        if islist:
            if idx == 0:
                w_avg = w_avg * fed_avg_freqs
            else:
                w_avg += w[idxs_users[idx]] * fed_avg_freqs
        else:
            if idx == 0:
                for key in w_avg:
                    w_avg[key] = w_avg[key] * fed_avg_freqs
            else:
                for key in w_avg:
                    w_avg[key] += w[idxs_users[idx]][key] * fed_avg_freqs

    return w_avg

def cosine_match_weights(sigma,U,V,idx_uesrs):
    n = max(idx_uesrs)
    threshold = torch.nn.Threshold(0.6, 0, inplace=False)
    lowr = [torch.zeros_like(sigma[0])] * (n+1)
    for i in idx_uesrs:
        lowr[i] = torch.matmul(U[i],V[i])
    glo_sigma = [torch.zeros_like(sigma[0])]*(n+1)
    score = torch.zeros([n+1 ,n+1])
    cos_sim = torch.nn.CosineSimilarity()
    for i in idx_uesrs:
        for j in idx_uesrs:
            score[i,j] = cos_sim(torch.flatten(lowr[i],1),torch.flatten(lowr[j],1) )
            score = threshold(score)
    score = f.softmax(score,dim=1)
    print(score)
    for i in idx_uesrs:
        for j in idx_uesrs:
            glo_sigma[i] += sigma[j] * score[i, j]
    return glo_sigma








def cluster_weights(w, datanumber):
    propmt_cluster = []
    for i in range(len(w)):
        prompt = w[i]['prompt_learner.ctx'].flatten(0).cpu()
        propmt_cluster.append(prompt.numpy())

    # cluster_matrix = linkage(propmt_cluster, 'average')
    # cluster_results = fcluster(cluster_matrix, 1, 'distance')
    cluster_model = AgglomerativeClustering(n_clusters=3, linkage="average", affinity="cosine")
    cluster_model = cluster_model.fit(propmt_cluster)
    cluster_results = cluster_model.labels_
    cluster_number = max(cluster_results) + 1
    cluster_group = [[] for i in range(cluster_number)]
    w_cluster = {cluster_i: None for cluster_i in range(cluster_number)}
    w_temp = copy.deepcopy(w[0])

    for idx in range(len(cluster_results)):
        cluster_group[cluster_results[idx]].append(idx)

    for num in range(cluster_number):
        client_list = cluster_group[num]
        total_data_points = sum([datanumber[r] for r in client_list])
        fed_avg_freqs = [datanumber[r] / total_data_points for r in client_list]
        for idx in range(len(client_list)):
            if idx == 0:
                prompt_avg = w[client_list[idx]]['prompt_learner.ctx'] * fed_avg_freqs[idx]
            else:
                prompt_avg += w[client_list[idx]]['prompt_learner.ctx'] * fed_avg_freqs[idx]
        w_temp['prompt_learner.ctx'] = prompt_avg
        w_cluster[num] = w_temp

    return w_cluster, cluster_group

def count_parameters(model,model_name):
    table = PrettyTable(["Modules", "Parameters"])
    total_params = 0
    for name, parameter in model.named_parameters():
        if model_name in name:
            # if not parameter.requires_grad: continue
            params = parameter.numel()
            table.add_row([name, params])
            total_params += params
    print(table)
    print(f"Total Trainable Params: {total_params}")
    return total_params