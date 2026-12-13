# Re-run paper notebook cells 1,3,5,7 with selectable split variants.
import json, sys, re, os
import numpy as np, torch, random
variant = sys.argv[1]   # clean | asrun
seed = int(sys.argv[2])
REPO=os.environ.get("PAPER_REPO", "/home/user/nanonetworking/multitx-cluster-guided")
nb=json.load(open(f"{REPO}/model_2tx.ipynb")); c=nb['cells']
src=lambda i: ''.join(c[i]['source'])
torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
G={'__name__':'__main__'}
c1=src(1).replace("./uniform_test/angle_results/all_results_enhanced.csv", f"{REPO}/dataset/angle_results/all_results_enhanced.csv")
if not os.path.exists("size_estimation_2Tx.csv"):
    exec(c1.replace('convert_wide_to_long("', 'convert_wide_to_long("') , G)
c3=src(3).replace("dataset/config.csv", f"{REPO}/dataset/config.csv")
assert "./uniform_test" not in c3 or True
c3=c3.replace("random_state=42", f"random_state={seed}")
if variant=="fair":
    # paper's exact test set (80/20, seed 42); validation carved out of the 80% train part
    pat=r"X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split\(\s*X, y, indices, test_size=0.30, random_state=\d+\s*\)"
    c3=re.sub(pat,"X_tv, X_test, y_tv, y_test, idx_tv, idx_test = train_test_split(X, y, indices, test_size=0.20, random_state=42)",c3)
    c3=re.sub(r"X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split\(\s*X_temp, y_temp, idx_temp, test_size=0.50, random_state=\d+\s*\)",
              "X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(X_tv, y_tv, idx_tv, test_size=0.125, random_state=42)",c3)
    assert "X_tv, X_test" in c3 and "X_tv, y_tv, idx_tv" in c3
if variant=="asrun":
    # 80/20 train/test; 'validation' == test (as printed outputs suggest)
    c3=c3.replace("test_size=0.30", "test_size=0.20")
    c3=re.sub(r"X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split\(\s*X_temp, y_temp, idx_temp, test_size=0.50, random_state=\d+\s*\)",
              "X_val, X_test, y_val, y_test, idx_val, idx_test = X_temp, X_temp, y_temp, y_temp, idx_temp, idx_temp", c3)
    assert "X_val, X_test, y_val, y_test, idx_val, idx_test = X_temp" in c3
c3=c3.replace('import matplotlib','import nonexistent_mpl')
exec(c3, G)
c5=src(5).replace('plt.show()','pass')
if variant=="asrun":
    c5=c5.replace('val_files   = set(split_df.loc[split_df["split"] == "validation", "file_index"].astype(int))',
                  'val_files   = set(split_df.loc[split_df["split"] == "test", "file_index"].astype(int))')
exec(c5, G)
c7=src(7).replace("./uniform_test/config.csv", f"{REPO}/dataset/config.csv")
if variant=="asrun":
    pass  # split csv test rows already = X_temp
exec(c7, G)
