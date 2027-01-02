# Exhaustive RVS-Ego Showcase Search Report (All Frames × All 28 Layers × All 4 Heads × All Questions)

## 1. Exhaustive Search Coverage
| Sample | Video ID | Frames | Questions | Fig. 2b Slots (L×T) | Fig. 2a/Joint Slots (Q×GT_F×L×H) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `ego:0` | `9198b9a4-8d8` | 1,800 | 259 | 50,400 | 7,041,937 |
| `ego:1` | `0fa75cb3-c4a` | 1,806 | 57 | 50,568 | 1,305,360 |
| `ego:2` | `879dd163-758` | 1,806 | 113 | 50,568 | 2,699,318 |
| `ego:3` | `cbfeb6c8-ec1` | 1,801 | 181 | 50,428 | 5,076,524 |
| `ego:4` | `6baa36c1-e4d` | 1,801 | 236 | 50,428 | 6,210,347 |

## 2. Global Top-5 Joint Fig. 2(a) + Fig. 2(b) Winners (Same Frame & Layer)
| Rank | Sample | Frame (`t`) | Layer / Head | Self Recall vs VNorm | Sink Leak (`Prior→Self`) | Mean IoU | Spread | Shared Drop | Score |
| ---: | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `ego:2` | `f339` (`678s`) | `L19 / H0` | **77.8%** vs 18.2% | **27.0%→4.8%** | 34.1% | **14.3%** | **29.8%** | 3.94 |
| 2 | `ego:3` | `f867` (`1734s`) | `L14 / H0` | **95.8%** vs 2.9% | **69.4%→46.9%** | 35.4% | **12.2%** | **25.6%** | 3.82 |
| 3 | `ego:3` | `f1543` (`3086s`) | `L19 / H0` | **70.3%** vs 44.1% | **24.2%→3.0%** | 35.5% | **13.3%** | **28.4%** | 3.18 |
| 4 | `ego:3` | `f1766` (`3532s`) | `L19 / H0` | **80.3%** vs 43.9% | **22.2%→4.2%** | 36.3% | **12.2%** | **25.3%** | 3.17 |
| 5 | `ego:1` | `f348` (`696s`) | `L19 / H0` | **70.4%** vs 43.1% | **29.9%→9.0%** | 37.8% | **12.8%** | **34.0%** | 2.99 |

## 3. Global Top-5 Standalone Fig. 2(a) Winners
| Rank | Sample | Frame (`t`) | Layer / Head | Self Recall vs VNorm | Sink Leak (`Prior→Self`) | Keep% | Question |
| ---: | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| 1 | `ego:3` | `f1187` (`2374s`) | `L19 / H0` | **98.6%** vs 1.6% | **37.3%→10.4%** | 34.2% | Does the video show page-turning? |
| 2 | `ego:1` | `f292` (`584s`) | `L19 / H0` | **98.3%** vs 3.3% | **30.3%→6.6%** | 38.8% | What is the setting of the video clip? |
| 3 | `ego:2` | `f1469` (`2938s`) | `L19 / H0` | **99.0%** vs 1.7% | **35.9%→10.9%** | 32.7% | What happens before using the tablet? |
| 4 | `ego:2` | `f627` (`1254s`) | `L19 / H0` | **99.3%** vs 0.7% | **31.0%→8.5%** | 36.2% | Explain the immediate scene in the video? |
| 5 | `ego:1` | `f344` (`688s`) | `L19 / H0` | **97.8%** vs 1.5% | **32.8%→9.0%** | 34.2% | Does the video show the subject entering a build |

## 4. Global Top-5 Standalone Fig. 2(b) Winners
| Rank | Sample | Frame (`t`) | Layer | Mean IoU | Spread | Shared Drop | Pad Rate | Score |
| ---: | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `ego:0` | `f1570` (`3140s`) | `L19` | **34.1%** | **13.3%** | **46.9%** | 32.6% | 0.66 |
| 2 | `ego:1` | `f966` (`1932s`) | `L19` | **32.5%** | **9.7%** | **48.6%** | 35.4% | 0.62 |
| 3 | `ego:1` | `f237` (`474s`) | `L14` | **28.1%** | **26.0%** | **7.6%** | 32.1% | 0.61 |
| 4 | `ego:3` | `f733` (`1466s`) | `L19` | **33.8%** | **9.7%** | **50.3%** | 33.0% | 0.60 |
| 5 | `ego:1` | `f344` (`688s`) | `L19` | **33.4%** | **9.7%** | **48.4%** | 33.4% | 0.58 |