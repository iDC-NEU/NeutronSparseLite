import argparse
import os

# 定义加载 .mtx 文件并保存为边列表的函数
def load_mtx_and_save_coo(dataset_name, mtx_file_path):
    import scipy.io
    import scipy.sparse as sp
    import numpy as np

    # 读取 .mtx 文件
    mtx = scipy.io.mmread(mtx_file_path)
    
    # 确保是稀疏矩阵
    if not sp.issparse(mtx):
        raise ValueError(f"The file {mtx_file_path} is not a sparse matrix!")
    
    # 获取行列索引和非零值
    row_indices = mtx.row  # 行索引
    col_indices = mtx.col  # 列索引
    
    # 生成边列表，每一行是两个索引，表示一个边
    edge_list = np.vstack([row_indices, col_indices]).T  # 转换为边列表的形式
    
    # 生成保存目录
    save_dir = f"../origin_data/data_coo/{dataset_name}"
    os.makedirs(save_dir, exist_ok=True)
    
    # 动态设置保存的边列表文件路径
    edge_list_file = f'{save_dir}/{dataset_name}_coo.txt'
    
    # 保存为 .txt 文件，每行是 "源节点 目标节点"
    np.savetxt(edge_list_file, edge_list, fmt='%d', delimiter=' ', comments='')
    
    print(f"Edge list saved to {edge_list_file}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Convert a Matrix Market graph to a COO edge list.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default="reddit", help="Graph name without the .mtx extension")
    args = parser.parse_args(argv)
    if args.dataset in ("", ".", "..") or "/" in args.dataset or "\\" in args.dataset:
        parser.error("--dataset must be a graph name without a directory")
    path = f'../origin_data/data_mtx/{args.dataset}.mtx'
    load_mtx_and_save_coo(args.dataset, path)


if __name__ == "__main__":
    main()
