import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing import image

# 加载轻量化MobileNetV2预训练模型
model = MobileNetV2(weights="imagenet", include_top=True)


def detect_seat_occupy(img_path):
    """
    输入座位图片路径，输出是否占座判断
    """
    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        return "图片读取失败"

    # 图像预处理，统一尺寸224*224
    img_resize = cv2.resize(img, (224, 224))
    img_arr = image.img_to_array(img_resize)
    img_arr = np.expand_dims(img_arr, axis=0)
    img_arr /= 255.0

    # 模型推理
    pred = model.predict(img_arr)
    max_conf = np.max(pred)

    # 简易判定逻辑：置信度大于0.7判定为物品占座
    if max_conf > 0.7:
        result = "检测到书本/物品占座，推送告警给管理员"
    else:
        result = "座位无人占用，状态正常"
    return result


# 测试示例
if __name__ == "__main__":
    test_img = "../data/test_seat.jpg"
    res = detect_seat_occupy(test_img)
    print("AI识别结果：", res)