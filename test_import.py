import sys
import os

# 打印当前工作目录
print(f"当前工作目录: {os.getcwd()}")

# 打印Python路径
sys.path.insert(0, os.getcwd())
print("Python路径:")
for path in sys.path:
    print(f"  {path}")

# 尝试导入Plot模块
try:
    import Plot
    print("成功导入Plot模块")
    
    # 尝试导入Plot_extended类
    try:
        from Plot import Plot_extended
        print("成功导入Plot_extended类")
    except Exception as e:
        print(f"导入Plot_extended类失败: {e}")
except Exception as e:
    print(f"导入Plot模块失败: {e}")