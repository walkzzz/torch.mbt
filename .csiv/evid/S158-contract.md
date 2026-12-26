# S158 探针证据

## 现象
0.1.310–0.1.313 四轮修的都是一类事：Int32 里算尺寸，算完直接进 Array::make。
每轮都是先在某个入口撞上 PanicError 才知道——因为护栏本身在覆盖率报告里就是未覆盖行，
没有任何测试走过它们。

## 探针
把 8 个会「放大形状」的入口排成矩阵，喂越限输入（空张量构造成本为 0）：
- broadcast: add(zeros([1, 65536]), zeros([65536, 1])) → 乘积 2^32
- pad 单轴: pad(zeros([1,1,1]), [2147483647, 0, 0, 0])
- pad 多轴: pad(zeros([1,1,1]), [32767, 32768, 32767, 32768])
- cat: cat([zeros([2^30,0]) × 4]) → 首轴 2^32
- concat: concat(zeros([2^30,0]), zeros([2^30,0]), dim=0) → 2^31
- conv2d padding=2^30-1
- conv2d padding=2^31-1
- stack: stack([zeros([65536,65536]) × 2], dim=0)

## 结果
八项全部 error（TorchError），无 PanicError，无形状不自洽的返回。
即前四轮的修法已经把这类入口守住了。

## 处置
ops/shape_limit_contract_sprint158_wbtest.mbt 固化：每个入口必须落在
「正常返回且 numel 自洽」或「TorchError」，PanicError 会让进程退出，
所以文件跑完本身就是断言。四目标 1239/1239。
