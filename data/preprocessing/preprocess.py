import numpy as np
import argparse
from tqdm import tqdm
import os
from collections import defaultdict

BEHAVIOR_MAP = {"retail":{'buy': 0, 'pv': 1, 'fav': 2, 'cart': 3},\
                "ijcai":{'buy': 0, 'pv': 1, 'fav': 2, 'cart': 3},\
                "yelp":{'pos': 0, 'neg': 1, 'neutral': 2, 'tip': 3}}

# | 数据集          | 键         | 含义            | 值 | 典型场景     |
# | ------------ | --------- | ------------- | - | -------- |
# | retail/ijcai | `buy`     | 购买            | 0 | 用户发生购买行为 |
# | retail/ijcai | `pv`      | 浏览(Page View) | 1 | 用户浏览商品   |
# | retail/ijcai | `fav`     | 收藏(Favorite)  | 2 | 用户收藏商品   |
# | retail/ijcai | `cart`    | 加购物车          | 3 | 用户加入购物车  |
# | yelp         | `pos`     | 正向评价          | 0 | 正面评论/评分  |
# | yelp         | `neg`     | 负向评价          | 1 | 负面评论/评分  |
# | yelp         | `neutral` | 中性评价          | 2 | 中性评论/评分  |
# | yelp         | `tip`     | 提示/建议         | 3 | 用户给出的建议  |


def split_history(input_list, max_seq_len = 50):
    sequences = []
    n = len(input_list)
    max_seq_len = min(max_seq_len, n - 1)

    # 生成“短序列”——模拟冷启动
    for end_index in range(1, max_seq_len):
        sequence = input_list[:end_index]
        next_item = input_list[end_index]
        sequences.append((sequence, next_item))
    # 生成“长序列”——滑动窗口
    for start_index in range(n - max_seq_len):
        sequence = input_list[start_index:start_index + max_seq_len]
        next_item = input_list[start_index + max_seq_len]
        sequences.append((sequence, next_item))
    
    train = sequences[:-2] if len(sequences) > 2 else [] # 去掉最后两条
    val = [sequences[-2]] if len(sequences) > 1 else [] # 倒数第二条单独留出来
    test = [sequences[-1]] if sequences else [] # 最后一条当测试


        # input_list = [10, 20, 30, 40, 50]
        # n = 5
        # max_seq_len = min(50, n-1) = 4
        # 短序列（end_index 1→3）
        # ([10],20)
        # ([10,20],30)
        # ([10,20,30],40)
        # 长序列（start_index 0→n-max_seq_len-1 = 0）
        # ([10,20,30,40],50)
        # sequences 列表
        # sequences = [
        # ([10],20),
        # ([10,20],30),
        # ([10,20,30],40),
        # ([10,20,30,40],50)
        # ]
        # len(sequences) == 4
        # 切片
        # sequences[:-2] → 去掉最后 2 条 → 前 2 条
        # sequences[-2]  → 倒数第 2 条 → 索引 2
        # sequences[-1]  → 最后一条   → 索引 3
        # 所以正确结果应该是
        # train = [ ([10],20), ([10,20],30) ]
        # val   = [ ([10,20,30],40) ]
        # test  = [ ([10,20,30,40],50) ]
    

    return train, val, test

def create_directory_if_not_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

def preprocess(dataset, augmented, seq_augmented, path = os.path.join("..", "raw_dataset"), output_path = os.path.join("..", "processed"), MBHT = False, interaction = False):
    if dataset not in ["retail", "ijcai", "yelp"]:
        raise ValueError("Wrong Argument")
    data = []
    user_sequence_map = defaultdict(list)
    behavior_sequence_map = defaultdict(list)
    original_user_sequence_map = defaultdict(list)
    with open(os.path.join(path, dataset+".txt"), 'r') as f:
        behavior_map = BEHAVIOR_MAP[dataset]
        for line in f.readlines():
            d = line.split('\t')
            u, i, b, t = int(d[0]), int(d[1]), str(d[2]), float(d[3].strip())
            if augmented:
                augmented_item = i * len(behavior_map) + behavior_map[b]
            else:
                augmented_item = i
            data.append((u, augmented_item, t, behavior_map[b]))
            user_sequence_map[u].append(augmented_item)
            original_user_sequence_map[u].append(i)
            behavior_sequence_map[u].append(behavior_map[b]+1) # add 1 to avoid padding conflict
    item_count = defaultdict(int)   # key=原始itemID, value=出现次数
    eligible_items = set()    # 最终白名单，元素可能是原始ID，也可能是 augmented ID
    # filter out items with less than 5 interactions, since we only take the last 50 interaction sequence, let's insure that the item has at least 5 interactions in the actual training sequence
    if augmented:
        filtering_user_sequence_map = original_user_sequence_map
    else:
        filtering_user_sequence_map = user_sequence_map
    for u in filtering_user_sequence_map:
        train_seq, _, _ = split_history(filtering_user_sequence_map[u])
        if len(train_seq) > 0:
            for i in train_seq[-1][0]:
                item_count[i] += 1
    if augmented:
        for i in item_count:
            if item_count[i] >= 5:
                eligible_items.add(i * len(behavior_map))
                eligible_items.add(i * len(behavior_map) + 1)
                eligible_items.add(i * len(behavior_map) + 2)
                eligible_items.add(i * len(behavior_map) + 3)
    else:
        for i in item_count:
            if item_count[i] >= 5:
                eligible_items.add(i)
    print(f"Number of eligible items: {len(eligible_items)}")


    filtered_user_sequence_map = defaultdict(list) # 过滤后的 item 序列
    filtered_behavior_sequence_map = defaultdict(list) # 过滤后的行为序列
    id_remap = {}  # 旧 ID → 新 ID 的字典
    interaction_count = 0    # 计数器，看删完后还剩多少条交互
    # 先给“白名单”里的每个商品分配一个新 ID
    for i, item in enumerate(eligible_items):  
        id_remap[item] = i + 1 # add 1 to avoid padding conflict
        # 例子 eligible_items = {10, 20, 30}  → 10→1, 20→2, 30→3
    if augmented:
        id_remap = {}
        for i, item in enumerate(eligible_items):
            id_remap[item] = item # do not do remapping if item is augmented   # 自己映射到自己
    for u in user_sequence_map:
        for i in range(len(user_sequence_map[u])):
            if user_sequence_map[u][i] in eligible_items:
                filtered_user_sequence_map[u].append(id_remap[user_sequence_map[u][i]])
                filtered_behavior_sequence_map[u].append(behavior_sequence_map[u][i])
                interaction_count += 1
    user_sequence_map = filtered_user_sequence_map
    behavior_sequence_map = filtered_behavior_sequence_map

    # “把交互数≥4的用户留下，打印剩余用户数和交互数，然后根据所有开关拼出唯一输出目录并新建好，为后面写文件做准备。”
    eligible_users = set()
    for u in user_sequence_map:
        if len(user_sequence_map[u]) >= 4:
            eligible_users.add(u)
    print(f"Number of eligible users: {len(eligible_users)}")
    print(f"Number of interactions: {interaction_count}")
    output_dir = os.path.join(output_path, f"{dataset}_argumented_{augmented}_seqaug_{seq_augmented}")
    file_path = f"{dataset}_argumented_{augmented}_seqaug_{seq_augmented}"
    if MBHT:
        output_dir = os.path.join(output_path, f"{dataset}_argumented_{augmented}_seqaug_{seq_augmented}_MBHT")
        file_path = f"{dataset}_argumented_{augmented}_seqaug_{seq_augmented}_MBHT"
    if interaction:
        output_dir = os.path.join(output_path, f"{dataset}_argumented_{augmented}_seqaug_{seq_augmented}_interaction")
        file_path = f"{dataset}_argumented_{augmented}_seqaug_{seq_augmented}_interaction"
    create_directory_if_not_exists(output_dir)
    
    tvt_sequence_map = defaultdict(tuple)
    tvt_behavior_map = defaultdict(tuple)
    if seq_augmented:
        for u in user_sequence_map:
            if len(user_sequence_map[u]) >= 4:
                tvt_sequence_map[u] = split_history(user_sequence_map[u][-50:], max_seq_len=49 if MBHT else 50)
                tvt_behavior_map[u] = split_history(behavior_sequence_map[u][-50:], max_seq_len=49 if MBHT else 50)
    else:
        for u in user_sequence_map:
            if len(user_sequence_map[u]) >= 4:
                tvt_sequence_map[u] = split_history(user_sequence_map[u], max_seq_len=49 if MBHT else 50)
                tvt_behavior_map[u] = split_history(behavior_sequence_map[u], max_seq_len=49 if MBHT else 50)
    print("Writing training sequences")
    with open(os.path.join(output_dir, file_path+".train.inter"), 'w') as f:
        if interaction:
            f.write('user_id:token\titem_id:token\tbehavior_id:float\n')
        else:
            f.write('user_id:token\titem_id_list:token_seq\titem_id:token\tbehavior_list:float_seq\n')
        for u in tqdm(tvt_sequence_map):
            if seq_augmented:
                if MBHT:
                    if dataset == 'yelp':
                        last_subsequence_i, last_subsequence_b = None, None
                        for subsequence_i, subsequence_b in zip(tvt_sequence_map[u][0], tvt_behavior_map[u][0]):
                            if subsequence_b[1] == 1: # last interaction is target interaction
                                last_subsequence_i, last_subsequence_b = subsequence_i, subsequence_b
                        if last_subsequence_i is not None:
                            item_id_list = " ".join(map(str, last_subsequence_i[0]))
                            behavior_list = " ".join(map(lambda x: str(x - 1), last_subsequence_b[0]))
                            f.write(f"{u}\t{item_id_list}\t{last_subsequence_i[1]}\t{behavior_list}\n")
                    else:
                        for subsequence_i, subsequence_b in zip(tvt_sequence_map[u][0], tvt_behavior_map[u][0]):
                            if subsequence_b[1] == 1: # last interaction is target interaction
                                item_id_list = " ".join(map(str, subsequence_i[0]))
                                behavior_list = " ".join(map(lambda x: str(x - 1), subsequence_b[0])) # MBHT uses 0-based indexing for behavior
                                f.write(f"{u}\t{item_id_list}\t{subsequence_i[1]}\t{behavior_list}\n")
                else:
                    for subsequence_i, subsequence_b in zip(tvt_sequence_map[u][0], tvt_behavior_map[u][0]):
                        item_id_list = " ".join(map(str, subsequence_i[0]))
                        behavior_list = " ".join(map(str, subsequence_b[0]))
                        f.write(f"{u}\t{item_id_list}\t{subsequence_i[1]}\t{behavior_list}\n")
            elif interaction:
                subsequence_i, subsequence_b = tvt_sequence_map[u][0][-1], tvt_behavior_map[u][0][-1]
                for i,b in zip(subsequence_i[0] + [subsequence_i[1]], subsequence_b[0] + [subsequence_b[1]]):
                    f.write(f"{u}\t{i}\t{b}\n")
            else:
                subsequence_i, subsequence_b = tvt_sequence_map[u][0][-1], tvt_behavior_map[u][0][-1]
                item_id_list = " ".join(map(str, subsequence_i[0]))
                behavior_list = " ".join(map(str, subsequence_b[0] + [subsequence_b[1]]))
                f.write(f"{u}\t{item_id_list}\t{subsequence_i[1]}\t{behavior_list}\n")
    print("Writing validation and test sequences")
    with open(os.path.join(output_dir, file_path+".val.inter"), 'w') as f:
        if not interaction:
            f.write('user_id:token\titem_id_list:token_seq\titem_id:token\tbehavior_list:float_seq\n')
            for u in tqdm(tvt_sequence_map):
                if (tvt_behavior_map[u][1][0][1] == 1): # last interaction is target interaction
                    if not MBHT:
                        behavior_list = tvt_behavior_map[u][1][0][0] + [tvt_behavior_map[u][1][0][1]]
                    else:
                        behavior_list = map(lambda x: x - 1, tvt_behavior_map[u][1][0][0])
                    behavior_list = " ".join(map(str, behavior_list))
                    item_id_list = " ".join(map(str, tvt_sequence_map[u][1][0][0]))
                    f.write(f"{u}\t{item_id_list}\t{tvt_sequence_map[u][1][0][1]}\t{behavior_list}\n")
        else:
            f.write('user_id:token\titem_id:token\tbehavior_id:float\n')
            for u in tqdm(tvt_sequence_map):
                if (tvt_behavior_map[u][1][0][1] == 1): # last interaction is target interaction
                    behavior = tvt_behavior_map[u][1][0][1]
                    target_item = tvt_sequence_map[u][1][0][1]
                    f.write(f"{u}\t{target_item}\t{behavior}\n")
    with open(os.path.join(output_dir, file_path+".test.inter"), 'w') as f:
        if not interaction:
            f.write('user_id:token\titem_id_list:token_seq\titem_id:token\tbehavior_list:float_seq\n')
            for u in tqdm(tvt_sequence_map):
                if (tvt_behavior_map[u][2][0][1] == 1): # last interaction is target interaction
                    if not MBHT:
                        behavior_list = tvt_behavior_map[u][2][0][0] + [tvt_behavior_map[u][2][0][1]]
                    else:
                        behavior_list = map(lambda x: x - 1, tvt_behavior_map[u][2][0][0])
                    behavior_list = " ".join(map(str, behavior_list))
                    item_id_list = " ".join(map(str, tvt_sequence_map[u][2][0][0]))
                    f.write(f"{u}\t{item_id_list}\t{tvt_sequence_map[u][2][0][1]}\t{behavior_list}\n")
        else:
            f.write('user_id:token\titem_id:token\tbehavior_id:float\n')
            for u in tqdm(tvt_sequence_map):
                if (tvt_behavior_map[u][2][0][1] == 1): # last interaction is target interaction
                    behavior = tvt_behavior_map[u][2][0][1]
                    target_item = tvt_sequence_map[u][2][0][1]
                    f.write(f"{u}\t{target_item}\t{behavior}\n")
    # save all behavioral types in a seperate file
    with open(os.path.join(output_dir, file_path+".val_all.inter"), 'w') as f:
        if not interaction:
            f.write('user_id:token\titem_id_list:token_seq\titem_id:token\tbehavior_list:float_seq\n')
            for u in tqdm(tvt_sequence_map):
                if not MBHT:
                    behavior_list = tvt_behavior_map[u][1][0][0] + [tvt_behavior_map[u][1][0][1]]
                else:
                    behavior_list = map(lambda x: x - 1, tvt_behavior_map[u][1][0][0])
                behavior_list = " ".join(map(str, behavior_list))
                item_id_list = " ".join(map(str, tvt_sequence_map[u][1][0][0]))
                f.write(f"{u}\t{item_id_list}\t{tvt_sequence_map[u][1][0][1]}\t{behavior_list}\n")
        else:
            f.write('user_id:token\titem_id:token\tbehavior_id:float\n')
            for u in tqdm(tvt_sequence_map):
                behavior = tvt_behavior_map[u][1][0][1]
                target_item = tvt_sequence_map[u][1][0][1]
                f.write(f"{u}\t{target_item}\t{behavior}\n")
    with open(os.path.join(output_dir, file_path+".test_all.inter"), 'w') as f:
        if not interaction:
            f.write('user_id:token\titem_id_list:token_seq\titem_id:token\tbehavior_list:float_seq\n')
            for u in tqdm(tvt_sequence_map):
                if not MBHT:
                    behavior_list = tvt_behavior_map[u][2][0][0] + [tvt_behavior_map[u][2][0][1]]
                else:
                    behavior_list = map(lambda x: x - 1, tvt_behavior_map[u][2][0][0])
                behavior_list = " ".join(map(str, behavior_list))
                item_id_list = " ".join(map(str, tvt_sequence_map[u][2][0][0]))
                f.write(f"{u}\t{item_id_list}\t{tvt_sequence_map[u][2][0][1]}\t{behavior_list}\n")
        else:
            f.write('user_id:token\titem_id:token\tbehavior_id:float\n')
            for u in tqdm(tvt_sequence_map):
                behavior = tvt_behavior_map[u][2][0][1]
                target_item = tvt_sequence_map[u][2][0][1]
                f.write(f"{u}\t{target_item}\t{behavior}\n")

# =============== 追加到文件最底部 ===============
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        choices=["retail", "ijcai", "yelp"],
                        help="dataset name")
    parser.add_argument("--path", type=str, default="../raw_dataset",
                        help="raw data dir (contains dataset.txt)")
    parser.add_argument("--output_path", type=str, default="../processed",
                        help="output dir")
    parser.add_argument("--argumented", action="store_true",
                        help="augment item id with behavior")
    parser.add_argument("--seqaug", action="store_true",
                        help="augment sequences via sliding window")
    parser.add_argument("--max_seq_len", type=int, default=50,
                        help="max sequence length for split_history")
    args = parser.parse_args()

    # 调用已有的 preprocess 函数
    preprocess(dataset=args.dataset,
               augmented=args.argumented,
               seq_augmented=args.seqaug,
               path=args.path,
               output_path=args.output_path)

    print(f"✅ 预处理完成 -> {args.output_path}/{args.dataset}_argumented_{args.argumented}_seqaug_{args.seqaug}")