import heapq
from typing import List, Dict, Set
import random

# ================== 模拟已有函数（同前）==================

class Obj:
    def __init__(self, name: str, value):
        self.name = name
        self.value = value

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        return isinstance(other, Obj) and self.name == other.name

    def __repr__(self):
        return f"Obj(name='{self.name}', value={self.value})"


def similiarii(img1: str, img2: str) -> float:
    if img1 == img2:
        return 1.0
    common = len(set(img1).intersection(set(img2)))
    max_len = max(len(img1), len(img2))
    base_sim = common / max_len
    return round(base_sim, 2)


def imgtoobjlist(img: str) -> List[Obj]:
    obj_map = {
        'img1.jpg': ['car', 'tree'],
        'img2.jpg': ['car', 'road'],
        'img3.jpg': ['tree', 'person'],
        'img4.jpg': ['person', 'dog'],
        'img5.jpg': ['cat', 'sofa'],
        'img6.jpg': ['car', 'person'],
        'query.jpg': ['car', 'tree', 'person','apple']
    }
    names = obj_map.get(img, ['unknown'])
    return [Obj(name=n, value=f"{n}_feat_from_{img}") for n in names]


def similiaroo(obj1: Obj, obj2: Obj) -> float:
    if obj1.name == obj2.name:
        return 1.0
    common = len(set(obj1.name).intersection(set(obj2.name)))
    max_len = max(len(obj1.name), len(obj2.name))
    base_sim = common / max_len if max_len > 0 else 0
    return round(base_sim, 2)


# ================== sjmap 类（已修改）==================

class sjmap:
    def __init__(self):
        self.adjlist: Dict = {}
        self.nodetype: Dict = {}

    def _are_objs_similar_sets(self, objs1: List[Obj], objs2: List[Obj], threshold: float) -> bool:
        """
        判断两个物体列表是否“语义上相等”：
        - 每个 objs1 中的 obj 在 objs2 中都有一个相似度 >= threshold 的匹配
        - 反之亦然（双向覆盖）
        """
        if not objs1 and not objs2:
            return True
        if not objs1 or not objs2:
            return False

        # 双向最大匹配覆盖
        matched1 = [False] * len(objs1)
        matched2 = [False] * len(objs2)

        for i, o1 in enumerate(objs1):
            for j, o2 in enumerate(objs2):
                if not matched2[j] and similiaroo(o1, o2) >= threshold:
                    matched1[i] = True
                    matched2[j] = True
                    break

        return all(matched1) and all(matched2)

    def construct(self,
                  imgs: List[str],
                  t_img_dup: float,
                  t_img_sim: float,
                  t_obj_dup: float,
                  t_obj_sim: float):

        self.adjlist.clear()
        self.nodetype.clear()

        all_imgs = []
        all_objs = set()

        # 收集所有图片和物体（去重）
        for img in imgs:
            all_imgs.append(img)
            objs = imgtoobjlist(img)
            for obj in objs:
                merged = False
                for existing_obj in all_objs:
                    if similiaroo(existing_obj, obj) >= t_obj_dup:
                        merged = True
                        break
                if not merged:
                    all_objs.add(obj)

        # 添加节点
        for img in all_imgs:
            if img not in self.adjlist:
                self.adjlist[img] = []
                self.nodetype[img] = 'image'

        for obj in all_objs:
            if obj not in self.adjlist:
                self.adjlist[obj] = []
                self.nodetype[obj] = 'object'

        # 添加 img -> obj 边
        img_to_objs = {}  # 缓存
        for img in all_imgs:
            objs = imgtoobjlist(img)
            img_to_objs[img] = objs
            for new_obj in objs:
                matched_obj = None
                for existing_obj in all_objs:
                    if similiaroo(existing_obj, new_obj) >= t_obj_dup:
                        matched_obj = existing_obj
                        break
                if matched_obj is None:
                    matched_obj = new_obj

                if matched_obj not in [n for n, w in self.adjlist[img]]:
                    self.adjlist[img].append((matched_obj, 1.0))
                    self.adjlist[matched_obj].append((img, 1.0))

        # 添加 img-img 边（现在使用内容一致性判断重复）
        for i, img1 in enumerate(all_imgs):
            for j, img2 in enumerate(all_imgs):
                if i >= j:
                    continue
                img_sim = similiarii(img1, img2)
                # 只有图像相似 且 物体内容一致 才视为重复
                objs1 = imgtoobjlist(img1)
                objs2 = imgtoobjlist(img2)
                if (img_sim >= t_img_dup and
                        self._are_objs_similar_sets(objs1, objs2, t_obj_dup)):
                    continue  # 视为重复，不加边
                if img_sim >= t_img_sim:
                    if img2 not in [n for n, w in self.adjlist[img1]]:
                        self.adjlist[img1].append((img2, img_sim))
                        self.adjlist[img2].append((img1, img_sim))

        # 添加 obj-obj 边
        obj_list = list(all_objs)
        for i, obj1 in enumerate(obj_list):
            for j, obj2 in enumerate(obj_list):
                if i >= j:
                    continue
                sim = similiaroo(obj1, obj2)
                if sim >= t_obj_dup:
                    continue
                if sim >= t_obj_sim:
                    if obj2 not in [n for n, w in self.adjlist[obj1]]:
                        self.adjlist[obj1].append((obj2, sim))
                        self.adjlist[obj2].append((obj1, sim))

        print(f"[construct] Built graph with {len(self.adjlist)} nodes.")

    def find(self, query_img: str, k: int, threshold: float) -> bool:
        """
        查找：失败时自动 update
        """
        if not self.adjlist:
            print("Graph not constructed yet.")
            self.update(query_img, imgtoobjlist(query_img))
            return False

        # 1. 找 top-k 最相似图片（排除内容重复的）
        img_nodes = [n for n, t in self.nodetype.items() if t == 'image']
        print(img_nodes)
        sims = []
        query_objs = imgtoobjlist(query_img)

        for img in img_nodes:
            if img == query_img:
                print("[find] Found same image. Success: true")
                return True
            img_sim = similiarii(query_img, img)
            img_objs = imgtoobjlist(img)
            # 排除“重复图片”：图像相似 + 内容一致
            if (img_sim >= 0.9 and
                    self._are_objs_similar_sets(query_objs, img_objs, 0.9)):
                continue  # 跳过重复图
            heapq.heappush(sims, (-img_sim, img))

        top_k_imgs = [heapq.heappop(sims)[1] for _ in range(min(k, len(sims)))]

        # 2. 获取这些图片关联的所有物体
        relevant_objs = set()
        for img in top_k_imgs:
            for neighbor, w in self.adjlist[img]:
                if self.nodetype.get(neighbor) == 'object':
                    relevant_objs.add(neighbor)

        # 3. 获取 query 图的物体
        query_objs = imgtoobjlist(query_img)

        # 4. 检查是否覆盖所有 relevant_objs
        covered = 0
        total = len(query_objs)
        for r_obj in query_objs:
            max_sim = max((similiaroo(r_obj, q_obj) for q_obj in relevant_objs), default=0.0)
            if max_sim >= threshold:
                covered += 1

        success = (covered == total)
        print(f"[find] Found {covered}/{total} objects covered. Success: {success}")

        if not success:
            print(f"[find] Localization failed. Updating map with '{query_img}'...")
            self.update(query_img, query_objs)

        return success

    def update(self, new_img: str, obj_list: List[Obj]):
        """添加新图片和物体"""
        if new_img not in self.adjlist:
            self.adjlist[new_img] = []
            self.nodetype[new_img] = 'image'

        added_objs = []
        for new_obj in obj_list:
            matched = False
            for existing_obj in self.adjlist:
                if isinstance(existing_obj, Obj) and similiaroo(existing_obj, new_obj) >= 0.95:
                    matched_obj = existing_obj
                    matched = True
                    break
            if not matched:
                matched_obj = new_obj
                self.adjlist[matched_obj] = []
                self.nodetype[matched_obj] = 'object'
                added_objs.append(matched_obj)

            if matched_obj not in [n for n, w in self.adjlist[new_img]]:
                self.adjlist[new_img].append((matched_obj, 1.0))
                self.adjlist[matched_obj].append((new_img, 1.0))

        # 连接新图到已有图
        for img in [n for n, t in self.nodetype.items() if t == 'image' and n != new_img]:
            sim = similiarii(new_img, img)
            if sim >= 0.1:
                if img not in [n for n, w in self.adjlist[new_img]]:
                    self.adjlist[new_img].append((img, sim))
                    self.adjlist[img].append((new_img, sim))

        for obj in added_objs:
            for other_obj in self.adjlist:
                if (other_obj != obj and isinstance(other_obj, Obj) and
                        self.nodetype.get(other_obj) == 'object'):
                    sim = similiaroo(obj, other_obj)
                    if sim >= 0.3:
                        if other_obj not in [n for n, w in self.adjlist[obj]]:
                            self.adjlist[obj].append((other_obj, sim))
                            self.adjlist[other_obj].append((obj, sim))

        print(f"[update] Added image '{new_img}' with {len(obj_list)} objects.")

# ================== 测试主函数 ==================

def main():
    mapper = sjmap()

    images = ['img1.jpg', 'img2.jpg', 'img3.jpg', 'img4.jpg', 'img5.jpg', 'img6.jpg']
    mapper.construct(
        imgs=images,
        t_img_dup=0.9,
        t_img_sim=0.5,
        t_obj_dup=0.9,
        t_obj_sim=0.4
    )
    print("\n--- Adjacency List (simplified) ---")
    for node, neighbors in mapper.adjlist.items():
        if len(neighbors) > 0:
            print(f"{node}: {[(str(n), round(w, 2)) for n, w in neighbors[:3]]}... ({len(neighbors)} neighbors)")
    print("\n--- Testing find (will auto-update on failure) ---")
    query_img = 'query.jpg'
    result = mapper.find(query_img, k=3, threshold=0.8)
    print(f"Final result: {result}")
    print("\n--- Adjacency List (simplified) ---")
    for node, neighbors in mapper.adjlist.items():
        if len(neighbors) > 0:
            print(f"{node}: {[(str(n), round(w, 2)) for n, w in neighbors[:3]]}... ({len(neighbors)} neighbors)")
    # 再次查询（应已学习）
    print("\n--- Retest find ---")
    mapper.find(query_img, k=3, threshold=0.8)


if __name__ == "__main__":
    main()