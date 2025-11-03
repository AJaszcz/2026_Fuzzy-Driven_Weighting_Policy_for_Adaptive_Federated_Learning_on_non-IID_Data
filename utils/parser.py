import re
import csv

log_file = "Results/cifar10/CIFAR10_fuzzy.log"
csv_file = "Results/cifar10/CIFAR10_fuzzy.csv"

round_pattern = re.compile(r"Round (\d+)")
# metrics_pattern = re.compile(
#     r"Mean acc old:\s*\d+:\s*([\d.]+),\s*new:\s*([\d.]+),\s*test:\s*([\d.]+)"
# )
metrics_pattern = re.compile(
    r"Mean acc old:\s*([\d.]+),\s*new:\s*([\d.]+),\s*test:\s*([\d.]+)"
)

rows = []

current_round = None

with open(log_file, "r") as f:
    for line in f:
        line = line.strip()

        round_match = round_pattern.search(line)
        if round_match:
            current_round = int(round_match.group(1))
            continue

        metrics_match = metrics_pattern.search(line)
        if metrics_match and current_round is not None:
            acc_old = float(metrics_match.group(1))
            acc_new = float(metrics_match.group(2))
            acc_test = float(metrics_match.group(3))

            rows.append([
                current_round,
                acc_old,
                acc_new,
                acc_test
            ])

# Write CSV
with open(csv_file, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["round", "acc_old", "acc_new", "acc_test"])
    writer.writerows(rows)

print(f"Saved {len(rows)} rows to {csv_file}")
