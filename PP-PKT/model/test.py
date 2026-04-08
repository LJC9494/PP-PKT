import pickle

# 1. 读取 pkl 文件
file_path = '../../测试/process_miner_atcoder_c.pkl'
with open(file_path, 'rb') as f:
    obj = pickle.load(f)

# 2. 打印对象类型
print("对象类型：", type(obj))

# 3. 如果是 dict / DataFrame / list 之类的，先看 keys 或长度
if isinstance(obj, dict):
    print("\n字典键：", list(obj.keys()))
    for k, v in obj.items():
        print(f"\n键: {k} --> 值类型: {type(v)}")
        try:
            print("值长度/shape：", len(v))
        except:
            pass

elif isinstance(obj, list):
    print("\n列表长度：", len(obj))
    print("前3项：", obj[:3])

else:
    # 打印对象的属性
    print("\n对象属性：", dir(obj))
    # 如果对象有 __dict__ 属性
    if hasattr(obj, '__dict__'):
        print("\n对象 __dict__：", obj.__dict__)

# 4. 额外：打印对象的简短字符串描述（防止过长）
print("\n对象的简短字符串描述：")
print(str(obj)[:2000])  # 打印前 2000 个字符
