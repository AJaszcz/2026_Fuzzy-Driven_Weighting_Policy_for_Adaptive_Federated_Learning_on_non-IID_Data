import numpy as np

# -------------------------
# Membership functions
# -------------------------

# def triangular(x, a, b, c):
#     if x <= a or x >= c:
#         return 0.0
#     elif x == b:
#         return 1.0
#     elif x < b:
#         return (x - a) / (b - a)
#     else:
#         return (c - x) / (c - b)
    
def triangular(x, a, b, c):
    return np.maximum(
        np.minimum(
            (x - a) / (b - a + 1e-9),
            (c - x) / (c - b + 1e-9)
        ),
        0.0
    )

# -------------------------
# Fuzzy evaluation per class
# -------------------------

# def class_priority_score(class_recall, class_prop, client_size):
#     # Memberships
#     recall_poor = triangular(class_recall, 0.0, 0.0, 0.5)
#     recall_mod = triangular(class_recall, 0.3, 0.6, 0.8)
#     recall_good = triangular(class_recall, 0.6, 1.0, 1.0)

#     prop_low = triangular(class_prop, 0.0, 0.0, 0.3)
#     prop_med = triangular(class_prop, 0.2, 0.5, 0.7)
#     prop_high = triangular(class_prop, 0.5, 1.0, 1.0)

#     size_small = triangular(client_size, 0.0, 0.0, 0.4)
#     size_med = triangular(client_size, 0.3, 0.6, 0.8)
#     size_large = triangular(client_size, 0.6, 1.0, 1.0)

#     rules = []

#     # Weak class focus
#     rules.append((recall_poor * prop_high, 0.9))
#     rules.append((recall_poor * prop_med, 0.7))

#     # Saturated class suppression
#     rules.append((recall_good * prop_high, 0.3))

#     # Size modulation
#     rules.append((size_large * recall_poor, 0.9))
#     rules.append((size_small * recall_mod, 0.5))

#     # Safety rule
#     # rules.append((recall_good * prop_low, 0.5))
#     rules.append((1.0, 0.5))

#     # Sugeno inference
#     numerator = sum(w * z for w, z in rules)
#     denominator = sum(w for w, _ in rules) + 1e-8

#     return numerator / denominator

def class_learning_demand(precision, recall):
    # Memberships
    p_low = triangular(precision, 0.0, 0.0, 0.5)
    p_med = triangular(precision, 0.3, 0.6, 0.8)
    p_high = triangular(precision, 0.6, 1.0, 1.0)

    r_low = triangular(recall, 0.0, 0.0, 0.5)
    r_med = triangular(recall, 0.3, 0.6, 0.8)
    r_high = triangular(recall, 0.6, 1.0, 1.0)

    rules = []

    # Your core reasoning
    rules.append((p_high * r_high, 0.1))  # VERY LOW
    rules.append((p_low * r_low, 0.9))    # VERY HIGH
    rules.append((p_high * r_low, 0.7))   # HIGH
    rules.append((p_low * r_high, 0.3)) # LOW

    # rules.append((p_med * r_low, 0.7)) # HIGH
    # rules.append((p_med * r_high, 0.3)) # LOW

    # rules.append((p_low * r_med, 0.7)) # HIGH
    # rules.append((p_high * r_med, 0.3)) # LOW

    # Smoothing
    rules.append((p_med * r_med, 0.5))

    # Baseline (always fires)
    rules.append((1.0, 0.5))

    num = sum(w * z for w, z in rules)
    den = sum(w for w, _ in rules)

    return num / den

def fuzzy_client_weight(
    client,
    class_precisions,
    class_recalls,
    max_client_size,
    alpha=0.5
):
    class_score = 0.0

    ld = {}
    for c in class_precisions:
        ld_c = class_learning_demand(
            class_precisions[c],
            class_recalls[c]
        )
        ld[c] = ld_c
        class_score += ld_c * client.class_proportions[c]

    size_factor = (client.dataset_size / max_client_size) ** alpha
    return size_factor * class_score, ld

# -------------------------
# Client aggregation weight
# -------------------------

# def compute_client_weight(client_stats, global_recalls, max_client_size):
#     """
#     client_stats:
#         n_k: int
#         class_counts: dict {class_id: count}
#     global_recalls:
#         dict {class_id: recall}
#     """
#     n_k = client_stats["n_k"]
#     client_size = n_k / max_client_size

#     total_weight = 0.0
#     num_classes = len(global_recalls)

#     for c, recall_c in global_recalls.items():
#         class_prop = client_stats["class_counts"].get(c, 0) / n_k
#         total_weight += class_priority_score(
#             recall_c, class_prop, client_size
#         )

#     return total_weight / num_classes

# # -------------------------
# # FedAvg with fuzzy weights
# # -------------------------

# def fuzzy_fedavg(client_models, client_stats, global_recalls):
#     max_size = max(c["n_k"] for c in client_stats)

#     weights = []
#     for stats in client_stats:
#         w = compute_client_weight(stats, global_recalls, max_size)
#         weights.append(w)

#     weights = np.array(weights)
#     weights /= weights.sum()

#     global_model = {}
#     for key in client_models[0].keys():
#         global_model[key] = sum(
#             weights[i] * client_models[i][key]
#             for i in range(len(client_models))
#         )

#     return global_model
