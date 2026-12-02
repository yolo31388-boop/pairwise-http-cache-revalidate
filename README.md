# pairwise-http-cache-revalidate

## 领域

应用开发

## 主题

缓存协商与失效广播

## 说明

校验按标签协商、请求按并发合并、失效按全局广播。

## 目录

- `fullstack/__init__.py`
- `fullstack/httpcache.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_httpcache.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
