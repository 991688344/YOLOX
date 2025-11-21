## 运行方式

````shell
# nano
python tools/train.py -f '/data/programmers/YOLOX-main/exps/example/custom/yolox_nano_dms.py' -d '3' -b '64' --fp16

# tiny
python tools/train.py -f '/data/programmers/YOLOX-main/exps/example/custom/yolox_tiny_dms.py' -d '1' -b '64' --fp16

### 恢复训练
python tools/train.py -f '/data/programmers/YOLOX-main/exps/example/custom/yolox_nano_dms.py' -d '1' -b '64' --resume -c "/data/programmers/YOLOX-main/YOLOX_outputs/yolox_nano_dms_20251113_154347/last_epoch_ckpt.pth" --fp16
```
````


## 性能消融

### 轮次1

`DeepWise`:

640\*384

1. Tiny: Backbone: True, Head: True :  (yolox\_tiny\_dms\_20251108\_190214 AP90:77)
2. Tiny: Backbone: True, Head: False:  (yolox\_tiny\_dms\_20251108\_205243 AP90:79 )
3. Tiny: Backbone: False, Head: True :（yolox\_tiny\_dms\_20251109\_110944，yolox\_tiny\_dms\_20251109\_211138 AP90:77）
4. Tiny: Backbone: False, Head: False: 90fps (已训练，准确率高，AP90:82)
5. Nona：Backbone: False, Head: False：（yolox\_nano\_dms\_20251109\_111624 AP90:78 ）
6. Nona：Backbone: False, Head: True：116\~126fps（+yolox\_nano\_dms\_20251109\_111945 AP90:79）

320\*192

1. Nano：320\*192 DWFT : 330 fps(./YOLOX\_outputs/yolox\_nano\_dms\_20251111\_195355、./YOLOX\_outputs/yolox\_nano\_dms\_20251111\_215636: 46.93)
2. Tiny: 320\*192 DWFF : 170fps (./YOLOX\_outputs/yolox\_tiny\_dms\_20251111\_195402: 47.39)
3. Nano：448\*224 DWFT 335fps : (./YOLOX\_outputs/yolox\_nano\_dms\_20251111\_200147: 55.03)

512\*288

4. Nano: 512\*288 DWFT : 180 fps (yolox\_nano\_dms\_20251112\_113344: 0.741) -11453 gpu0
5. Tiny：512\*288 DWFT 107 fps : (yolox\_tiny\_dms\_20251112\_113548: 0.731) -11454 gpu1
6. Tiny：512\*288 DWFF 98 fps : (yolox\_tiny\_dms\_20251112\_113714: ep1300:0.749++) -11455 gpu1

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=OTQ5YWIzMGViMGY5Y2FhMzlkMTk3ZjU3ZDZiN2YyOTVfZDFmdEY4enJXQjJzV2N6djhIYzFxVWo0dWlPT0p5OEtfVG9rZW46RVdHTmJIRnRTbzdOT1F4ZGlsVWN1SGdJbjdmXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

7. #S：512\*288 DWFT 73 fps : (yolox\_s\_dms\_20251112\_113802: epoch415:0.67) -11456 gpu2（中止）
8. #S：512\*288 DWFF 63 fps : (yolox\_s\_dms\_20251112\_114221: epoch160:0.71) -11457  gpu2 （中止）
9. Tiny：512\*288 DWTT  154 fps : ( yolox\_tiny\_dms\_20251112\_154652: 0.713) -11456  gpu2

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=ZTIzYjYzZjNmNWU5NDVkMzE5ZjcxNmIzOWUyMWQ2MzBfam5pNTJTcW9TckdqeWlTT0Rad1cwN1VOVzMzOE9ibzBfVG9rZW46T2dVSWIwYlJmb21NYWV4MVMzVGNWRW9nbnpnXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

10. Nano: 512\*288 DWFF : 165 fps (yolox\_nano\_dms\_20251112\_150504: 0.747) -11459 gpu0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=MzhjYmE2NWI3NGJlZGMwODU0NjIxNGU1ZTljZjFkMGFfUmpKa1Azb2htQjEwVG02cFNJVU5janpQeUlMaDlTcEdfVG9rZW46T1VrVGJuT3B5b3cwYVN4MFpNYmN3bUtVbkszXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

544\*320 (\~14pixle padding)

4. Nano:  DWFT : 128 fps (yolox\_nano\_dms\_20251112\_155005: 0.767) -11457 gpu2

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=Y2ExZTliYjg0MGU3MWQyODdmZGY4NmE2ZWRhOGNiNzNfRWNJcEpiR0V1eThFcTlNRTh1WWx1WmM2QmlpM29uaXBfVG9rZW46VXkyVmJjNDNHb2RNS3d4cElmWGNWam14bmVkXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

5. Nano:  DWFF :  125 fps (yolox\_nano\_dms\_20251112\_162924: 0.792) +11461 gpu0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=NGNlNDcxN2JlODY3NjI5YTRkMmY1MzM4NzcyNmIxYzZfSjRnY0N1VHNFdFA1QVJDZ0xOQUpidHVnVVFvdEl2cUNfVG9rZW46VTUwMmJ4MEpwbzkxYzJ4ZDhLa2NNeVE0bk5lXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

6. Tiny： DWTT 112 fps : (yolox\_tiny\_dms\_20251112\_190808: 0.774) +11460 gpu2

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=MDhjNTBjNjdlNGIxMjM1OTJiMjE4ZTU1MzVlMWY3YWFfSWRmMGFWdkZEWXJXWE1CSm5JbFdhWGx0cnF2b1k2NGJfVG9rZW46WDRoNGJJdXJwb1FVall4OVpVSmM0WXRVblpkXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

7. Tiny： DWFT 77 fps : (yolox\_tiny\_dms\_20251112\_180823: 0.814) +11462 gpu2 3000轮次

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=MDYzNmJlYWVlZmUzMzYxNGMyODk3NWIzNGM1Yjc5ZjdfU0hKb3gxVUw5d3U5c2hSdWtVcUZ4YlZRNEtyeEgzbEZfVG9rZW46VWF2VWI3WHZhb0xrMHJ4a0NJcWNmRXAxbkpjXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

8. Tiny： DWFF fps : (: ) +1145 gpu1

640\*384

1. Base line: Nano:  DWFT :  113 fps (yolox\_nano\_dms\_20251112\_114348: 0.789) +11458 gpu0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=NjY4MjIxZDMyMjE4YWJkMzY2OGRjZjZmOWZkNzljODRfS0tCUDNPMkNsV2JBb2lCOWttSm05b1FDVUh6UzZoQ0VfVG9rZW46VXZ3NmJzcWVjb2pxMGl4Qzk4bGN6bUVnblpmXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

2. Nano:  DWFF :   fps (yolox\_nano\_dms\_20251112\_193247 : 0.821) +11453 gpu0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=ZjEyYmYxNjFlOTgwZDYwMTgwMDFmMWFiYmMxNDYzZThfeXd1YWozNENpa3pBd2V1V245Z3ZXSFVaZEFVSGUycURfVG9rZW46UFR2SmJiYzFBbzlmZTJ4U0ZlRGNFbmkzbkFiXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

3. Tiny:  DWTT :   fps (yolox\_tiny\_dms\_20251112\_193504 :  0.815) +11454 gpu0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=NGU0NTNmNGI2YzNhNjFiNzYxZTA1OTRhZGY5Y2ZiY2NfVHBybDhMZzdUSWZpMXo5MXU3elQxSWhNUzhMTmNrUW9fVG9rZW46WnpFcGJuNUU3b2hqRmh4Y1BKMGNQZWtLbm5nXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

4. Tiny:  DWFT :   fps (yolox\_tiny\_dms\_20251112\_193624 :  0.832) +11455 gpu1

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=NjNiYzA5N2FiMDk5NjZhMDg1MjMzYzhjMzI1MDc0ZGRfZkZidzNqcWI5R0xXZFNJSjVqYTFXaE5CVk9TUm9yTXBfVG9rZW46TUNna2JEbHQyb1VRUG54OThuTWN3SHhkblpiXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

5. Tiny:  DWFF :   fps (yolox\_tiny\_dms\_20251112\_193733 :  0.838) +11456 gpu1

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=NjhmMzIxMGRhYWEyOTI0ZThkNTZmODE5NTI0YTBjYzRfTzR2YmtkbDVKS2lkbmJxNmNSaThLdHFqNm5FNzNHMXFfVG9rZW46RnAyR2Iwdlhrb0JhY1l4T2hiZmMyVjVSbjhkXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)


| Size     | Model | DeepWise | FPS   | Epoch | Acc   | Still Rise? | 续训？ |
| -------- | ----- | -------- | ----- | ----- | ----- | ----------- | ------ |
| 320\*192 | Nano  | DWFT     | 330   | 1300  | 46.93 | -           | <br/>  |
| <br/>    | Tiny  | DWFF     | 170   | 1300  | 47.39 | -           | <br/>  |
| <br/>    | <br/> | <br/>    | <br/> | <br/> | <br/> | <br/>       | <br/>  |
| 512\*288 | Nano  | DWFT     | 180   | 1300  | 0.741 | -           | <br/>  |
| <br/>    | <br/> | DWFF     | 165   | 1300  | 0.747 | -           | √     |
| <br/>    | Tiny  | DWTT     | 154   | 1300  | 0.713 | -           | <br/>  |
| <br/>    | <br/> | DWFT     | 107   | 1300  | 0.731 | -           | <br/>  |
| <br/>    | <br/> | DWFF     | 98    | 1300  | 0.749 | Y+          | √     |
| <br/>    | <br/> | <br/>    | <br/> | <br/> | <br/> | <br/>       | <br/>  |
| 544\*320 | Nano  | DWFT     | 128   | 1300  | 0.767 | -           | <br/>  |
| <br/>    | <br/> | DWFF     | 125   | 1300  | 0.792 | -           | √     |
| <br/>    | Tiny  | DWTT     | 112   | 2475  | 0.774 | Y++         | √     |
| <br/>    | <br/> | DWFT     | 77    | 2840  | 0.814 | -           | √     |
| <br/>    | <br/> | DWFF     | <br/> | <br/> | <br/> | <br/>       | <br/>  |
| <br/>    | <br/> | <br/>    | <br/> | <br/> | <br/> | <br/>       | <br/>  |
| 640\*384 | Nano  | DWFT     | 113   | 820   | 0.789 | Y+          | √     |
| <br/>    | <br/> | DWFF     | <br/> | 2615  | 0.821 | Y           | √     |
| <br/>    | Tiny  | DWTT     | <br/> | 2475  | 0.815 | -           | <br/>  |
| <br/>    | <br/> | DWFT     | <br/> | 1610  | 0.832 | Y+          | √     |
| <br/>    | <br/> | DWFF     | <br/> | 1625  | 0.838 | Y           | <br/>  |

### 轮次2

根据上一轮初步结果继续训练3000步长的实验，及时清除中间epoch模型。

```Python
find /data/programmers/YOLOX-main/YOLOX_outputs/* | grep epoch_ | grep -v last

find /data/programmers/YOLOX-main/YOLOX_outputs/* | grep epoch_ | grep -v last | xargs -I{} rm -rf {}
```

超参数设置为

```Python
self.enable_mixup = False
# self.aug = False  #### 禁用增强
# prob of applying mosaic aug
self.mosaic_prob = 0.7
# prob of applying mixup aug
self.mixup_prob = 0.1
```

```Python
# nano
python tools/train.py -f '/data/programmers/YOLOX-main/exps/example/custom/yolox_nano_dms.py' -d '3' -b '64' --fp16

# tiny
python tools/train.py -f '/data/programmers/YOLOX-main/exps/example/custom/yolox_tiny_dms.py' -d '1' -b '64' --fp16

### 恢复训练
python tools/train.py -f '/data/programmers/YOLOX-main/exps/example/custom/yolox_nano_dms.py' -d '1' -b '64' --resume -c "/data/programmers/YOLOX-main/YOLOX_outputs/yolox_nano_dms_20251113_154347/last_epoch_ckpt.pth" --fp16
```

```Python
tail ./YOLOX_outputs/yolox_nano_dms_20251113_174506/train_log.txt

tensorboard --logdir=/data/programmers/YOLOX-main/YOLOX_outputs/yolox_nano_dms_20251113_174506/tensorboard/ --host=0.0.0.0 --port=11453
```

(288, 512)

1. Nano：DWFF 165 fps : (yolox\_nano\_dms\_20251113\_161629-yolox\_nano\_dms\_20251113\_174330: 0.812) +11451 gpu 0.

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=NWIwNGM3NzA1MzI0NGUzMzRmM2E4NDI5NTU0NWU4OGJfdVRLM0xwZ0Ztc0lwNjhIOUw1cml4U29acFdPU09HNnpfVG9rZW46VXRmcWJxYW9Lb0dMR0l4WlM3SGNqMldrbk5iXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

2. Tiny：DWFF 98 fps : (yolox\_tiny\_dms\_20251113\_153945: 0.826) +11452 gpu 0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=Zjg5MTc2ZmIyMWFmNTI2MTI1NmYwMzVhNTNiZDRhZGVfUDBIM2JaQWJSNGNENW5mbmZ6ZEtxN2RYWnVmWTl0Q3BfVG9rZW46Qkp5SmJjYmMyb3VBelV4Z2J5aGMwVXZnbkxnXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

(320, 544)

1. Nano：DWFF 125 fps : (yolox\_nano\_dms\_20251113\_154043: 0.829) +11453 gpu 0

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=YmI0YjZlYzA5NzA3MDBhNDkzMjk1NzQyNTc4ZmMwNjNfbTZHeHNaMmxZQ0M5NkFYclBkcW1qMW5QZWplaERyRUpfVG9rZW46RkJHNmJydmZLb2pNbXd4M3Jkd2MxNUFJbnlnXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

2. Tiny：DWTT 112 fps : (yolox\_tiny\_dms\_20251113\_160145: 0.812) +11454 gpu 1

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=MjVmMTM5NzQ4MjAzNDE3ZTBkZDc1YzU0Yzk0YWQ5NDhfQ1IyM01XejNNWmdTZE5QWW9SUkdrVDJYRlptV3NzdGlfVG9rZW46R1IwbmJQQTVXb1BvbkZ4RDFhVGN2UjRZbnhnXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

3. Tiny：DWFT 77 fps : (yolox\_tiny\_dms\_20251113\_154235: 0.834) +11455 gpu 1

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=ZWE3ODBkNGI5ZTM0ZDRjMjIwYjZjMTU2Mjk1ZmRmYmZfUVN1NjF6RVA2WEw4a3R1WHZ6TkZWbU9Xc3kxWnlBYm5fVG9rZW46TnNMemJWNXkyb1R5WG14ZTRldWNlNUxmblliXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

(384, 640)

1. Nano：DWFT 113 fps : (yolox\_nano\_dms\_20251113\_154347-yolox\_nano\_dms\_20251114\_135443: 0.829) +11456 gpu 2

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=Y2U4Y2Y4YzE3MWI1YjM2OTE1NTA1OTA3YWM5N2Q3YTJfRURiZDAxMHhGV2d1MW9lMnFWYjlXMmJVUXhvaFpnN1JfVG9rZW46VERoZmJRS2dSb2JZc2p4dm5RWWNhN0V1blVnXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

2. Nano：DWFF 105 fps : (yolox\_nano\_dms\_20251113\_154412-yolox\_nano\_dms\_20251113\_174506: 0.834) +11457 gpu 1

![](https://o7vs3jdubs.feishu.cn/space/api/box/stream/download/asynccode/?code=OTk5YzczNjMyMTQ4ZmFlMzUzZTllZmZhNmQ2ODhiZmFfV2Q1cDZrczBpRWxoak5TWDk3TExIeVlXRzFCNklMRkpfVG9rZW46VWhvWWJkOHo4bzFoSDd4SXBNbWN1QkkxbmdnXzE3NjM1MjA5MjI6MTc2MzUyNDUyMl9WNA)

3. Tiny：DWFT  65 fps : (: ) +11458 gpu 3(中止)


| Size     | Model | DeepWise | FPS   | Epoch | Acc   | Acc（2轮） | Still Rise? | <br/> |
| -------- | ----- | -------- | ----- | ----- | ----- | ---------- | ----------- | ----- |
| 320\*192 | Nano  | DWFT     | 330   | 1300  | 46.93 | <br/>      | -           | <br/> |
| <br/>    | Tiny  | DWFF     | 170   | 1300  | 47.39 | <br/>      | -           | <br/> |
| <br/>    | <br/> | <br/>    | <br/> | <br/> | <br/> | <br/>      | <br/>       | <br/> |
| 512\*288 | Nano  | DWFT     | 180   | 1300  | 0.741 | <br/>      | -           | <br/> |
| <br/>    | <br/> | DWFF     | 165   | 1300  | 0.747 | 0.812      | -           | √    |
| <br/>    | Tiny  | DWTT     | 154   | 1300  | 0.713 | <br/>      | -           | <br/> |
| <br/>    | <br/> | DWFT     | 107   | 1300  | 0.731 | <br/>      | -           | <br/> |
| <br/>    | <br/> | DWFF     | 98    | 1300  | 0.749 | 0.826      | Y+          | <br/> |
| <br/>    | <br/> | <br/>    | <br/> | <br/> | <br/> | <br/>      | <br/>       | <br/> |
| 544\*320 | Nano  | DWFT     | 128   | 1300  | 0.767 | <br/>      | -           | <br/> |
| <br/>    | <br/> | DWFF     | 125   | 1300  | 0.792 | 0.829      | -           | √    |
| <br/>    | Tiny  | DWTT     | 112   | 2475  | 0.774 | 0.812      | Y++         | <br/> |
| <br/>    | <br/> | DWFT     | 77    | 2840  | 0.814 | 0.834      | -           | <br/> |
| <br/>    | <br/> | DWFF     | <br/> | <br/> | <br/> | <br/>      | <br/>       | <br/> |
| <br/>    | <br/> | <br/>    | <br/> | <br/> | <br/> | <br/>      | <br/>       | <br/> |
| 640\*384 | Nano  | DWFT     | 113   | 820   | 0.789 | 0.829      | Y+          | <br/> |
| <br/>    | <br/> | DWFF     | 105   | 2615  | 0.821 | 0.834      | Y           | √    |
| <br/>    | Tiny  | DWTT     | <br/> | 2475  | 0.815 | <br/>      | -           | <br/> |
| <br/>    | <br/> | DWFT     | 65    | 1610  | 0.832 | --         | Y+          | <br/> |
| <br/>    | <br/> | DWFF     | <br/> | 1625  | 0.838 | <br/>      | Y           | <br/> |
