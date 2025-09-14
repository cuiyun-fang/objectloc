import random
from difflib import SequenceMatcher

class sjmap:
    def __init__(self):
        # 图的邻接表：键为节点（图片或物体），值为相邻节点集合
        self.adj = {}
        self.images = set()    # 当前图中的图片节点集合
        self.objects = set()   # 当前图中的物体节点集合
        # 相似度阈值，在构建时初始化
        self.img_dup_thresh = None
        self.obj_dup_thresh = None
        self.img_sim_thresh = None
        self.obj_sim_thresh = None

    def imgtoobjlist(self, image):
        """
        模拟从一张图片中提取物体列表。
        随机生成1~3个物体，每个物体用{'name': 名称, 'value': 特征字符串}表示。
        物体名称形如 object_i，特征字符串形如 <image_path>_obj<i>。
        """
        obj_list = []
        n = random.randint(1, 3)  # 随机物体数量
        for i in range(1, n + 1):
            obj = {
                "name": f"object_{i}",
                "value": f"{image}_obj{i}"
            }
            obj_list.append(obj)
        return obj_list

    def similiarii(self, img1, img2):
        """
        模拟计算两张图片的相似度（这里基于图片路径字符串的相似性）。
        返回 SequenceMatcher 计算的字符相似度比例（0~1）。
        """
        return SequenceMatcher(None, img1, img2).ratio()

    def similiaroo(self, obj1, obj2):
        """
        模拟计算两个物体特征值的相似度（基于字符串相似性）。
        支持传入物体字典或直接传入特征字符串。
        """
        val1 = obj1['value'] if isinstance(obj1, dict) else obj1
        val2 = obj2['value'] if isinstance(obj2, dict) else obj2
        return SequenceMatcher(None, val1, val2).ratio()

    def construct(self, images, img_dup_thresh, obj_dup_thresh, img_sim_thresh, obj_sim_thresh):
        """
        构建图结构：
        - 添加图片节点和对应物体节点，
        - 根据阈值判断重复节点合并或添加相似边。
        """
        # 保存阈值配置
        self.img_dup_thresh = img_dup_thresh
        self.obj_dup_thresh = obj_dup_thresh
        self.img_sim_thresh = img_sim_thresh
        self.obj_sim_thresh = obj_sim_thresh

        for image in images:
            # 检查图片是否与已有节点重复
            duplicate_found = False
            rep_image = None
            for existing in self.images:
                if self.similiarii(image, existing) >= img_dup_thresh:
                    duplicate_found = True
                    rep_image = existing
                    break
            if duplicate_found:
                print(f"发现重复图片: {image} 与已存在的 {rep_image}, 不再添加.")
                continue

            # 添加新图片节点
            self.images.add(image)
            if image not in self.adj:
                self.adj[image] = set()

            # 提取图片的物体列表并添加物体节点
            obj_list = self.imgtoobjlist(image)
            for obj in obj_list:
                val = obj['value']  # 物体特征字符串
                # 检查物体是否与已有物体节点重复
                dup_obj_found = False
                rep_obj = None
                for existing_obj in self.objects:
                    if self.similiaroo(val, existing_obj) >= obj_dup_thresh:
                        dup_obj_found = True
                        rep_obj = existing_obj
                        break
                if dup_obj_found:
                    print(f"发现重复物体: {val} 与已存在物体 {rep_obj}, 合并节点.")
                    # 将图片节点连接到已有物体节点
                    self.adj[image].add(rep_obj)
                    self.adj[rep_obj].add(image)
                else:
                    # 添加新物体节点
                    self.objects.add(val)
                    self.adj[val] = set()
                    # 建立图片与物体的关联边
                    self.adj[image].add(val)
                    self.adj[val].add(image)
                    # 检查新物体与其他物体的相似度，添加相似边
                    for existing_obj in list(self.objects):
                        if existing_obj == val:
                            continue
                        sim_val = self.similiaroo(val, existing_obj)
                        if sim_val >= obj_sim_thresh and sim_val < obj_dup_thresh:
                            self.adj[val].add(existing_obj)
                            self.adj[existing_obj].add(val)
            # 检查新图片与其他图片的相似度，添加相似边
            for existing_img in self.images:
                if existing_img == image:
                    continue
                sim_val = self.similiarii(image, existing_img)
                if sim_val >= img_sim_thresh and sim_val < img_dup_thresh:
                    self.adj[image].add(existing_img)
                    self.adj[existing_img].add(image)

    def find(self, image, k):
        """
        查找与给定图片最相似的 k 个图片节点，判断该图片的物体是否已在这些节点中出现。
        若相似图片的每个物体在输入图片中都有匹配，则返回 True，否则返回 False。
        """
        if not self.images:
            return False
        # 计算与每个已有图片的相似度
        sims = []
        for img in self.images:
            sims.append((self.similiarii(image, img), img))
        sims.sort(key=lambda x: x[0], reverse=True)
        top_k_images = [img for _, img in sims[:k]]

        # 收集 top-k 相似图片的所有物体节点集合1
        set1 = set()
        for img in top_k_images:
            for neighbor in self.adj[img]:
                if neighbor in self.objects:
                    set1.add(neighbor)
        # 提取输入图片的物体集合2
        obj_list = self.imgtoobjlist(image)
        set2 = {obj['value'] for obj in obj_list}
        # 比对集合1和集合2
        for obj_val in set1:
            matched = False
            for obj_val2 in set2:
                if self.similiaroo(obj_val, obj_val2) >= self.obj_sim_thresh:
                    matched = True
                    break
            if not matched:
                return False
        return True

    def update(self, image, obj_list):
        """
        将新图片节点及给定的物体列表加入图中，按照构建时相同规则处理重复和相似关系。
        """
        # 检查图片是否与已有节点重复
        duplicate_found = False
        rep_image = None
        for existing in self.images:
            if self.similiarii(image, existing) >= self.img_dup_thresh:
                duplicate_found = True
                rep_image = existing
                break
        if duplicate_found:
            print(f"新图片 {image} 与已存在图片 {rep_image} 重复, 略过添加.")
            return

        # 添加新图片节点
        self.images.add(image)
        if image not in self.adj:
            self.adj[image] = set()
        # 添加物体节点及边
        for obj in obj_list:
            val = obj['value']
            dup_obj_found = False
            rep_obj = None
            for existing_obj in self.objects:
                if self.similiaroo(val, existing_obj) >= self.obj_dup_thresh:
                    dup_obj_found = True
                    rep_obj = existing_obj
                    break
            if dup_obj_found:
                print(f"新图片物体 {val} 与已存在物体 {rep_obj} 重复, 合并节点.")
                self.adj[image].add(rep_obj)
                self.adj[rep_obj].add(image)
            else:
                self.objects.add(val)
                self.adj[val] = set()
                self.adj[image].add(val)
                self.adj[val].add(image)
                # 检查物体相似关系，添加边
                for existing_obj in list(self.objects):
                    if existing_obj == val:
                        continue
                    sim_val = self.similiaroo(val, existing_obj)
                    if sim_val >= self.obj_sim_thresh and sim_val < self.obj_dup_thresh:
                        self.adj[val].add(existing_obj)
                        self.adj[existing_obj].add(val)
        # 添加图片相似边
        for existing_img in self.images:
            if existing_img == image:
                continue
            sim_val = self.similiarii(image, existing_img)
            if sim_val >= self.img_sim_thresh and sim_val < self.img_dup_thresh:
                self.adj[image].add(existing_img)
                self.adj[existing_img].add(image)

# 主函数测试
if __name__ == "__main__":
    sj = sjmap()
    # 固定随机种子以使示例结果可复现
    random.seed(10)
    images = ["image1", "image1", "image2", "imgA", "imgB"]
    # 构建图结构，设置阈值：图片重复阈值0.9，物体重复阈值1.0，图片相似阈值0.5，物体相似阈值0.5
    sj.construct(images, img_dup_thresh=0.9, obj_dup_thresh=1.0, img_sim_thresh=0.5, obj_sim_thresh=0.5)
    # 输出构建后的节点和邻接表
    print("\n构建的图节点:")
    print("图片节点:", sorted(sj.images))
    print("物体节点:", sorted(sj.objects))
    print("邻接表:")
    for node in sorted(sj.images):  # 图片节点的邻接
        neighbors = sorted(sj.adj[node])
        print(f"{node} -> {neighbors}")
    for node in sorted(sj.objects):  # 物体节点的邻接
        neighbors = sorted(sj.adj[node])
        print(f"{node} -> {neighbors}")

    # 测试 find 功能
    new_image = "photo1"
    random.seed(2)  # 固定种子以确定新图片物体提取结果
    result = sj.find(new_image, k=2)
    print(f"\n对新图片 {new_image} 调用 find(k=2) 结果:", "已识别 (True)" if result else "未识别 (False)")

    # 测试 update 功能
    if not result:
        obj_list = sj.imgtoobjlist(new_image)
        sj.update(new_image, obj_list)
        print(f"\n加入新图片 {new_image} 后，图中图片节点:", sorted(sj.images))
        print("加入新图片后，新增的物体节点:", [obj['value'] for obj in obj_list])
        print(f"新图片 {new_image} 的邻接节点:", sorted(sj.adj[new_image]))

