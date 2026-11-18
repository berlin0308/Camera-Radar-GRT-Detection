# Radar datasets, the raw-data ecosystem, replication, and nuScenes densification

Research lane, 2026-11-19. Read-only survey: web reading plus the repo. No code, no GPU, no dataset download, no access request sent.
Not for the 11/20 oral; Po-Lin asked out of curiosity. Every number below comes from a page or paper opened this session (URLs in §6).
"not verified" means I could not confirm it from a source I opened. "My estimate" means it is my judgement, not a source.

## 0. Five-line answer

1. **Raw I/Q?** K-Radar: no. It ships a 4D power tensor (range × Doppler × azimuth × elevation) with no I/Q and no ADC, about 12–16 TB for 35K frames. RADIATE: no. It is a spinning Navtech radar that gives range-azimuth images with no Doppler. Datasets that do release raw ADC: I/Q-1M, ColoRadar, RADIal, RaDelft, RaDICaL (access unclear), and a few small ones. None combines raw ADC + camera + LiDAR + 3D boxes + adverse weather.
2. **Why so few?** Data volume (hundreds of MB per frame), vendors that keep raw access closed, and every radar having its own chirp and antenna layout, so a model does not carry over. Most licences are non-commercial.
3. **Can we replicate on them?** K-Radar: needs GRT retrained from scratch, which our non-goals forbid; RADIATE: not possible (no Doppler, not I/Q). ColoRadar is the only one where the GRT authors already fine-tuned GRT (about 30 min on one RTX 4090), but it has no camera, no boxes and no weather. RADIal and RaDelft need GRT retrained (different antenna arrays).
4. **nuScenes + super-resolution?** Published work does turn sparse radar points into LiDAR-like clouds, and it helps (§4), but it fills in plausible structure learned from LiDAR; it cannot recover detections that CFAR and the vendor filter already threw away. On nuScenes-Occupancy a radar-only model reaches IoU 21.3 against 34.1 for LiDAR. Verdict: not worth it on nuScenes for our claim; worth a one-week probe on our own I/Q-1M data, because it tests whether a densified CFAR baseline closes the gap to GRT (§4.5).
5. **Not verified:** dataset sizes for RADIal, ColoRadar, RaDelft, Oxford, Boreas; weather coverage for RADIal, RaDelft, VoD, Oxford; RaDICaL access (both project pages refused my fetch); venues of four of the densification papers.

## 1. Dataset table

Reference row first, then the datasets Po-Lin asked about, then the rest. "RA" = range-azimuth, "RAD" = range-azimuth-Doppler, "RAED" adds elevation.

### 1a. Radar, lowest data level, size, other sensors

| Dataset | Radar hardware / type | Lowest level released | Size | Other sensors |
|---|---|---|---|---|
| **I/Q-1M** (ours) | TI AWR1843Boost, single-chip FMCW; cube (256 range, 64 Doppler, 8 az, 2 el) | **Raw I/Q (ADC)** | 1M frames, 29 h; 3.2 TB (repo `CLAUDE.md`) | LiDAR, fisheye camera, IMU |
| **K-Radar** | "RETINA-4ST" imaging radar, forward only (107° az × 37° el), 10 Hz | **4D power tensor (RAED)**, power measurements only. No ADC or I/Q (RaDelft Table I: "No ADC data") | 35K frames; tensors ≈ 12 TB (paper) / ≈ 16 TB (README); LiDAR 0.6 TB, cameras 0.4 TB | Ouster os2-64 and os1-128 LiDAR, 4 ZED2i stereo cameras, RTK-GPS, IMU |
| **RADIATE** | Navtech CTS350-X **spinning** radar, 360°, 0.175 m range res, 1.8° az res | **RA image**, no Doppler | 5 h of radar, 3 h annotated (44K labelled images); GB not verified | ZED stereo camera, Velodyne HDL-32E, GPS/IMU |
| **ColoRadar** | TI AWR1843BOOST single-chip (3 TX/4 RX, 10 Hz, 12 m max range) **and** TI cascaded MMWCAS (12 TX/16 RX, 5 Hz) | **Raw ADC** for both; also heatmaps and single-chip point targets | ≈ 2 h (paper), 2.4 h / 82k frames (GRT table 1); GB not verified | Ouster OS1-64 LiDAR, IMU, pose ground truth; **no camera** |
| **RADIal** | Valeo HD radar, 12 TX × 16 RX = 192 virtual channels, 103 m range, 0.1° az res | **Raw ADC** (4 files, one per radar chip) | 2 h, 91 sequences, ≈ 25k synchronized frames; GB not verified | 5 MP camera, 16-layer LiDAR, GPS, CAN |
| **RaDelft** | TI MMWCAS-RF-EVM cascade on the roof; sparse 86×7 virtual array, poor elevation | **ADC**, radar cubes, point clouds | 16,975 frames at 10 Hz (seven ≈ 5-min scenes); GB not verified | RoboSense Ruby Plus 128-layer LiDAR, 1936×1216 camera, odometry |
| **RaDICaL** | TI IWR1443BOOST single-chip (3 TX/4 RX, mostly 2 TX via TDM) *(from a search summary; the project page returned HTTP 410 and the data bank 403 when I opened them)* | **Raw ADC** (RaDelft's table also lists "ADC") | 104 min / 189,000 frames (RaDelft Table I); GB not verified | RealSense D435i RGB-D, IMU; **no LiDAR** |
| **RADDet** | Stationary radar, RAD tensor 256 range × 64 Doppler × 256 az (README config); chip and band not verified | RAD tensor; an ADC folder exists on a third-party Baidu mirror (RaDelft's table says "no ADC": conflict) | 10,158 frames | Stereo camera |
| **CARRADA** | 77 GHz FMCW, 2 TX × 4 RX (8 virtual), 4 GHz sweep, 0.20 m range res; chip not verified | RAD tensors (RA/RD maps); no ADC (per RaDelft Table I) | 12,666 frames (21 min), 30 sequences; 23 GB download (90 GB extracted) + 176 GB RAD tensors | Camera |
| **CRUW / ROD2021** | Two perpendicular 77 GHz FMCW arrays (2 TX/4 RX), 0.23 m range res | RA "RF images"; no ADC (per RaDelft Table I) | ≈ 400K frames, 3.5 h; GB not verified | Camera |
| **Oxford Radar RobotCar** | Navtech CTS350-X **spinning**, 4.38 cm range res, 0.9° rotation res, up to 163 m | RA scan | 280 km; GB not verified | Dual Velodyne HDL-32E, plus the RobotCar camera/GPS suite |
| **Boreas** | Navtech CIR304-H **spinning**, 360°, 0.0438 m range res | RA scan | > 350 km, one year of repeated routes; GB not verified | 128-channel Velodyne Alpha Prime, FLIR Blackfly S camera, Applanix GNSS-INS |
| **View-of-Delft (VoD)** | ZF FRGen21 3+1D radar, ≈ 13 Hz | **Point cloud** (1, 3 or 5 accumulated scans) | 8,600 frames (README) | Velodyne 64 LiDAR, 1936×1216 stereo camera |
| **TJ4DRadSet** | 4D imaging radar; model not verified | **Point cloud** | 7,757 frames, 44 sequences | LiDAR + camera exist; the README says only the radar data is currently released ("due to policy restrictions"), so release status not verified |
| **nuScenes** | 5 × 77 GHz FMCW long-range radars, 13 Hz, ≤ 250 m; model not verified | **Point list from vendor firmware** (x, y, RCS, velocity, validity flags) | 1.3M radar sweeps, 1,000 scenes, 5.5 h | 6 cameras, 1 LiDAR (400k sweeps), GPS/IMU |
| Newer: **Rad-R** (Sep 2026) | 4-chip TI MMWCAS-RF-EVM cascade, 192 virtual channels | **Raw ADC** | 9 runs; GB not verified | IMU, temperature, GPS, camera. Single session, hardware-fault focus, not a perception benchmark |
| Newer: **RadarRGBD** (2025) | TI AWR2243 | Point clouds + "raw radar matrices" (level not verified) | not verified | Kinect V2 RGB-D |

### 1b. Labels, weather, licence, access

| Dataset | Labels | Weather / conditions | Licence | Access |
|---|---|---|---|---|
| **I/Q-1M** | None needed (LiDAR is the supervision) | Daylight and fair weather only (GRT Limitations) | not re-checked | OSN bucket via rclone (repo `CLAUDE.md`) |
| **K-Radar** | **3D boxes**, 93.3K objects, 5 classes, tracking IDs | **Fog, rain, sleet, light/heavy snow, night**; 58 sequences, in Korea | **CC BY-NC-ND** data, Apache-2.0 code; commercial use through Zeta Mobility | (a) login on the KAIST server (the shared login is printed in the repo docs; I did not use it), (b) a Google-Drive subset with a Doppler-collapsed tensor and radar point clouds (size not re-checked; an earlier repo doc says about 1 TB), (c) full set on a **16 TB+ HDD you mail them**, non-profit only |
| **RADIATE** | **2D rotated boxes on the radar image** (x, y, w, h, angle), 8 classes, > 200K instances; no 3D boxes | Sun, night, rain, **dense fog, heavy snow**; UK | **CC BY-NC-SA 4.0**, non-commercial academic | **Registration form**; they email Dropbox access to a verified organisational address. I stopped here |
| **ColoRadar** | None (pose ground truth only) | Indoor, mine, outdoor, longboard; no weather | **Apache-2.0** | Direct download from the CU Boulder ARPG site |
| **RADIal** | 2D vehicle boxes in the camera image, vehicle position in radar BEV (R, A, Doppler, power), free-space mask; **vehicles only, 8,252 labelled frames** | City, highway, country roads; country and weather not verified | No LICENSE file in the repo; not verified | Link in the README (file-hosting redirect); the README notes past storage outages |
| **RaDelft** | **No object boxes.** Automatic point-wise semantic labels (4 classes) from LiDAR + camera (paper at ICASSP 2025 per README) | Delft scenes (city, campus, suburb); weather not verified | **Research Use License / restricted EULA** (dataset holds personal data such as faces and plates) | 4TU.ResearchData, restricted: accept the EULA |
| **RaDICaL** | None | Indoor-leaning; not verified | **CC BY 4.0** (SDK README); the SDK also says "currently under review and will be made available soon" | Project page returned HTTP 410: **not verified** |
| **RADDet** | RAD-space boxes (`boxes`, `cart_boxes`), 6 classes; stationary radar | Not verified | **CC BY 4.0** | OneDrive (Google Drive links dead); ADC on Baidu mirror |
| **CARRADA** | RA and RD boxes, sparse points, dense masks | Not verified | Repo is GPL-3.0; the data licence is not stated in the README | Download script plus personal web page for the RAD tensors |
| **CRUW** | Object class + location in the RF image (cars, pedestrians, cyclists) from camera-radar alignment; no 3D boxes; test labels withheld, evaluation server | Parking lot, campus road, city street, highway | Devkit MIT; data licence not verified | Website; evaluation server |
| **Oxford Radar RobotCar** | No object labels (ground-truth radar odometry) | Weather coverage not verified | **CC BY-NC-SA 4.0** | Registration page |
| **Boreas** | **3D boxes, collected in sunny weather only** | **Rain, falling snow**, seasons (paper abstract); Toronto; night not verified | **CC BY 4.0** | Anonymous AWS S3 (`aws s3 sync s3://boreas`, `--no-sign-request`) |
| **VoD** | **3D boxes**, 13 classes, track IDs | Not verified | Free for **non-commercial research**; only Master/PhD students and staff of academic or non-profit institutions | Request form on the VoD website, signed licence |
| **TJ4DRadSet** | 3D boxes (KITTI format), 7 classes | Normal, bright light and dark; rain not mentioned | Non-commercial, **university students only** | Sign an NDA (Chinese) and email it from your advisor's address; batches processed Mondays. I stopped here |
| **nuScenes** | **3D boxes**, 1.4M | Night and rain (Boston, Singapore) | **CC BY-NC-SA 4.0**; non-commercial | Account + accept terms of use |

Notes on the table:

- K-Radar's `uniqueness.md` calls K-Radar and RaDelft the only public 4D (RAED) tensor sets, and says tensor datasets like ColoRadar, RADIal and SCORP are 3D. RaDelft's own Table I lists K-Radar as "RAED, no ADC data".
- 2026 statement from the Rad-R paper (author claim): existing public sets "either release raw ADC samples under nominal operating conditions or provide processed tensors across varied scenes and weather". That matches what I found: raw I/Q and bad weather do not coexist in any public dataset I opened.
- Not covered: SCORP (listed with ADC/RAD, 3,913 frames in RaDelft's Table I), MilliPoint, RadarHD, NTU4DRadLM, Dual Radar, MSC-RAD4R, ADUULM-360 (radar point clouds), Zendar. I did not open their pages.

## 2. Why raw radar data is scarce, and why models do not transfer

### 2.1 Reasons (with quotes)

| Reason | Evidence |
|---|---|
| **Volume.** A frame of raw or tensor data is orders of magnitude larger than a LiDAR frame | K-Radar: a full 4D tensor needs "260MB … 64×256×107×37 × 32 / 8"; 12 TB for 35K frames, versus 0.6 TB of LiDAR and 0.4 TB of camera (`docs/dataset.md`, paper §5.1). K-Radar records the forward 107° only because 360° "requires a prohibitively large amount of memory". I/Q-1M: 3.2 TB of raw I/Q for 1M frames |
| **Vendors keep it closed.** Automotive radar chips output detections, not ADC | K-Radar README: "most 4D radar hardware providers restricted external release of raw tensor data due to technology protection and security policies". This is the authors' assumption, not a measured fact |
| **Tooling is brittle** | GRT paper: "Tooling for raw I/Q … is often brittle, poorly documented … limiting the availability and scale of both raw mmWave datasets and the models which operate on raw data" |
| **CFAR point clouds dominate** | GRT paper: "due to the dominance of CFAR point clouds in radar processing, as well as the high data rate of raw mmWave radar data, most radar toolchains only process point-cloud data" |
| **Licences** | Almost every labelled set with adverse weather is non-commercial (table 1b). Permissive ones (ColoRadar Apache-2.0, Boreas CC BY 4.0, RADDet CC BY 4.0) have no weather or no raw data |
| **Small sets** | GRT Table 1: before I/Q-1M the largest raw single-chip sets were RaDICaL (3.6 h) and ColoRadar (2.4 h) |

### 2.2 Why a model trained on one radar does not move to another

K-Radar's README (synthesizer section) puts it directly: "4D radar allows lots of variations on HW design (e.g., chirp design, antenna pattern, and CFAR), it shows data with different distributions even for the same object, unlike camera and LiDAR … 4D radar AI developed for specific hardware only shows reasonable performance on that hardware, and whenever the hardware changes, datasets need to be built again."

The concrete differences, from the sources:

| Axis | Example |
|---|---|
| Antenna layout and angular resolution | ColoRadar's own table: single-chip azimuth resolution 11.3°, cascaded 1.05°; elevation 45° vs 22.5°. RADIal: 192 virtual channels. RaDelft: sparse 86×7 URA. I/Q-1M: 8 az × 2 el |
| Chirp / waveform | I/Q-1M settings differ in max Doppler and range (indoor 11.2 m / 1.2 m/s, outdoor and bike 22.4 m, bike 8.0 m/s). ColoRadar single-chip: 12 m max range, 0.125 m range resolution. CRUW: 0.23 m. Oxford: 4.38 cm |
| Data level | Spinning radars give an RA image per revolution; no Doppler, no elevation. Vendor radars give point lists with onboard filtering |
| Processing | K-Radar's tensor holds power measurements only (no I/Q); GRT uses complex ADC cubes it builds itself (`xwr.rsp.numpy.AWR1843Boost`) |
| Scene and country | K-Radar App. G: pre-training on K-Radar "does not directly guarantee a strong improvement on RADIATE" because power distributions, resolution (0.46 m vs 0.175 m) and driving side differ |

### 2.3 What GRT expects, and what it claims about transfer

**Input (repo + paper).** `GRT/nrdk/grt/config/transforms/radar.yaml` builds the spectrum from raw I/Q with `xwr.rsp.numpy.AWR1843Boost` (no windowing, no padding) and `xwr.nn.PhaseAngle` (amplitude + phase). The paper: "(slow time, TX, RX, fast time) I/Q stream, we perform a 4-Dimensional FFT to obtain (range, Doppler, azimuth, elevation) dense 4D radar data cubes of size (256, 64, 8, 2) … as two channels consisting of the amplitude and phase angle … patched along the range and Doppler dimensions into patches of size 4 × 2(×8 × 2), yielding … 2048 patch tokens." "All traces used a fixed resolution of 64 Doppler and 256 range bins."

**What it claims.**

- Key finding: "Radar models can generalize to different settings and radar configurations (Sec. 5.2), as well as across objectives (with some fine-tuning)."
- Section 5.2: a model trained on indoor + outdoor + bike beats models trained on each alone, "despite the differences in these settings". The three settings differ in chirp parameters (Dmax, Rmax) but use one radar type.
- ColoRadar: "despite using a modulation and resolution (128 range × 128 Doppler) which is not present in our dataset, GRT can be run without any architectural modifications … After fine-tuning until validation loss convergence (≈30 minutes of training using a single RTX 4090), GRT achieves substantially lower Chamfer distance than baselines trained only on ColoRadar." Geometric mean 0.98 m vs 1.19 (diffusion) and 1.73 (RadarHD) (Table 5).
- The limit, in their words: "since I/Q-1M uses a single type of radar, we cannot evaluate generalization across different antenna configurations — only radar configurations."
- I found **no zero-shot cross-dataset number** in the paper. "Generalize" means "fine-tunes in half an hour", not "runs unchanged". Earlier repo docs already note GRT asserts weather robustness but never tests it.
- GRT's own ablations show what raw data buys (Table 4, relative test loss): replacing the azimuth axis by an angle-of-arrival estimate +28.0 %; CFAR thresholding of the cube +31.5 %; no Doppler FFT +22.5 %; amplitude-only instead of complex +0.04 % (not significant). These are the closest in-paper numbers for "what a point-cloud pipeline throws away".

## 3. Can our method be replicated on other datasets?

Our method, in one line: frozen GRT on I/Q-1M-style I/Q → decoder tokens → fused with a camera BEV in Simple-BEV → near-range 3D detection, stress-tested in simulated weather, supervised by clean single-frame LiDAR occupancy.

What every port needs, in order: (1) a radar front end that produces GRT's (256, 64, 8, 2) cube, or a retrained GRT; (2) LiDAR occupancy supervision that is clean; (3) a camera with calibration to the radar; (4) labels for the detection head.

| Dataset | What would have to change | Effort (my estimate) | Blocker | Verdict |
|---|---|---|---|---|
| **K-Radar** | GRT cannot read a 64×256×107×37 power tensor. The tokenizer, patching and decoder assume 8 az × 2 el complex channels, so a new GRT would be trained on K-Radar's tensor with no pretrained weights. LiDAR occupancy GT exists (os1-128) but is itself degraded in the fog/snow sequences. Camera: 4 ZED2i stereo, pinhole, not our fisheye model, so camera-to-BEV is retrained. 3D boxes exist, so Table-5-style scoring is possible | 6+ weeks; a 16 TB+ drive and shipment, or the Google-Drive subset (probably > 100 GB; rule 7 needs OK first) | Our non-goal "no training GRT from scratch". Data licence is CC BY-NC-ND. Tensor is power only, not I/Q | **Needs GRT retrained from scratch → outside scope.** What is feasible: use K-Radar's Doppler-collapsed polar tensor and radar point clouds for the *CFAR/point-cloud baseline* and real fog/snow LiDAR degradation (already noted in `research-redirection-2026-10-13.md` §4) |
| **RADIATE** | The radar is a spinning scanner producing a magnitude RA image: no I/Q, no Doppler, no elevation. GRT's ablation shows dropping Doppler costs +22.5 % loss even *with* the other axes | Not applicable | The input GRT needs does not exist | **Not possible.** A different radar encoder (range-azimuth U-Net) plus camera would run, but that is another method and does not test the claim about raw I/Q |
| **ColoRadar** | Single-chip AWR1843BOOST + DCA1000 gives raw ADC from the same chip family, but with a different waveform (12 m max range; the GRT authors ran it at 128 range × 128 Doppler). They fine-tuned GRT and published results (Table 5) | Re-doing the fine-tune: 30 min on a 4090 (GRT paper). Camera-side: **none exists** | No camera, no boxes, no weather, mostly indoor; so none of our headline claims can be tested | **Works with GRT after a short fine-tune** (demonstrated by the GRT authors). Useful only as a sanity check that our decoder-token pipeline is not I/Q-1M-specific |
| **RADIal** | 192-channel virtual array, different waveform. GRT's tokenizer expects 8×2 az/el, so it needs a new tokenizer and retraining or heavy fine-tuning. LiDAR is 16-layer, so the occupancy GT is much sparser than I/Q-1M's. Camera 5 MP pinhole; extrinsics are provided. Labels: vehicles only, 2D boxes | 4–6 weeks | Array mismatch; weak LiDAR supervision; no verified licence or weather | **Needs GRT retrained.** Not recommended |
| **RaDelft** | Sparse 86×7 virtual array, poor elevation; ADC and cubes exist; 128-layer LiDAR gives dense GT, the same style of supervision as GRT; the dataset has no object boxes (point-wise semantic labels only) | 4–6 weeks | Array mismatch; restricted EULA; no 3D boxes; weather not verified | **Needs GRT retrained.** Closest in supervision style, but cannot test detection or weather |
| **RaDICaL** | IWR1443 ADC with RGB-D, no LiDAR; indoor-leaning | not applicable | No LiDAR GT, access unclear | **Not worth it** |
| **nuScenes, VoD, TJ4DRadSet** | They have no I/Q. GRT cannot run. They *can* host the "camera + CFAR/point-cloud" baseline against standard 3D-detection numbers | 1–2 weeks for a baseline port | — | **Not possible for GRT.** Baseline-only |
| **Boreas, Oxford** | Spinning radar like RADIATE | — | — | **Not possible** |

Bottom line for Po-Lin's question: **no public dataset lets us redo the C+R vs C+L story with frozen GRT.** The two properties that make I/Q-1M special (raw I/Q from a single-chip radar, with a clean LiDAR label) never coexist with a camera plus adverse weather elsewhere. The only transferable part is the *baseline side* (CFAR point cloud + camera), which K-Radar, VoD and nuScenes can host.

Licence note for Po-Lin (not a legal reading): the data of K-Radar, RADIATE, nuScenes, Oxford and VoD is non-commercial, TJ4D is students only. Rule 11 covers non-commercial *code*; whether non-commercial *data* used for research evaluation matters for the Oshkosh hand-over is a question for him and Matt.

## 4. nuScenes radar points: can super-resolution make them look like GRT's output?

### 4.1 What nuScenes gives you

The devkit's `RadarPointCloud` documents 18 fields per return: `x y z dyn_prop id rcs vx vy vx_comp vy_comp is_quality_valid ambig_state x_rms y_rms invalid_state pdh0 vx_rms vy_rms`. The state fields show that the vendor has already filtered: "invalid due to low RCS", "invalid cluster due to high mirror probability", "invalid cluster because it is a harmonics", "valid cluster with high probability of being a 50 deg artefact". The nuScenes paper counts "up to 40 radar returns at 10 m and 10 at 50 m" inside a box; the devkit's example file has 125 points per sweep. I/Q-1M gives 256 × 64 × 8 × 2 complex cells per frame.

### 4.2 Prior work (found and opened this session)

| Work | Venue / year | Input → output | Data | Reported gain | Caveat |
|---|---|---|---|---|---|
| Sless et al., [arXiv 1904.00415](https://arxiv.org/abs/1904.00415) | ICCV Workshops 2019 (from the CVF open-access URL in a search result; that PDF not opened) | Clustered radar → occupancy grid, learned inverse sensor model, LiDAR-derived labels | **nuScenes** | mIoU 0.439 vs 0.349 (ray tracing), 0.244 (delta ISM), 0.223 (Gaussian ISM); occupied-class IoU only 0.108. Aggregating 10 / 20 frames: +12.5 % / +16.7 % mIoU over 1 frame | 2D, 3 classes, 2019 |
| LiCROcc, [arXiv 2407.16197](https://arxiv.org/abs/2407.16197) | arXiv Jul 2024; venue not verified | Radar (+ LiDAR/camera teacher) → semantic occupancy | **nuScenes-Occupancy** | Radar-only R-LiCROcc IoU 21.3 / mIoU 8.5; baselines: camera C-CONet 20.1 / 12.8, LiDAR PointOcc 34.1 / 23.9, radar-only PointOcc 21.9 / 7.4. Abstract: mIoU +44.1 % over its (unnamed) baseline | Teacher uses LiDAR + camera at training |
| 4D-ROLLS, [arXiv 2505.13905](https://arxiv.org/abs/2505.13905) | arXiv May 2025; venue not verified | 4D radar points → occupancy, **LiDAR supervision only** | MSC (90k frames), NTU4DRadLM; not nuScenes | Radar-only Chamfer 0.79–2.79 (5 MSC sequences) vs 0.58–1.50 for the LiDAR-input baseline ALSO-L (ratio 1.0–2.2×) | Different radar and a different method on the LiDAR side; shows the radar-vs-LiDAR gap even with LiDAR supervision |
| Radar-diffusion (Luan et al.), [arXiv 2404.06012](https://arxiv.org/abs/2404.06012) | arXiv Apr 2024; venue not verified | 3D radar points → dense LiDAR-like cloud, mean-reverting diffusion | **View-of-Delft**, RadarHD data | On VoD (2D metrics) vs RadarHD: CD 0.34 → 0.19, UCD 0.45 → 0.15, FID_BEV 247 → 118 (authors: 58.4 % average gain) | The baseline is another densifier, not raw points. On RadarHD data CD got worse (0.44 → 0.59) because the model adds points the LiDAR does not have. The authors say this themselves |
| R2LDM, [arXiv 2503.17097](https://arxiv.org/abs/2503.17097) | **IROS 2025** (arXiv comment) | 4D radar points → dense cloud, latent voxel diffusion | **VoD** + own GPAL set | 6–10× more points. VoD detection mAP raw → densified: all-area 24.92 → 30.37; driving corridor 47.41 → 58.38; pedestrian 18.54 → 23.89, cyclist 23.15 → 34.10, car unchanged (33.07 → 33.11) | The authors note the added points "no longer have a true correspondence with the LiDAR" |
| Zhang et al. cross-modal diffusion, [arXiv 2403.08460](https://arxiv.org/abs/2403.08460) | "submitted to RA-L" (arXiv comment); GRT cites it as the diffusion baseline [70] | **Raw-ADC-derived range-azimuth-Doppler heatmap** (not points) → LiDAR-like cloud | **ColoRadar**, own set | Chamfer (m) OS-CFAR → diffusion: ARPG lab 2.73 → 0.96, EC hallways 2.84 → 1.04, Aspen 2.12 → 0.51, Edgar 4.13 → 0.44; **Longboard 5.31 → 5.47 (worse), Outdoors 3.02 → 2.37** | Big gains indoors, small or none in moving outdoor scenes. GRT's Table 5 reports the same diffusion numbers (0.96, 1.04, 0.51, 5.47, 2.37, 0.44) against GRT's 0.78, 1.04, 0.61, 2.63, 1.84, 0.36 |
| RadarHD, [arXiv 2206.09273](https://arxiv.org/abs/2206.09273) | ICRA 2023 (library record from search; arXiv v2 Jul 2023) | Raw-I/Q range-azimuth image → LiDAR-like point cloud | Own 200k pairs, AWR1843; abstract says "diverse indoor settings" | 24 cm error vs LiDAR, "3.5× superior to traditional radar point-clouds" | Indoor, 2D; input is the radar image, not points |
| RaDelft detector, [arXiv 2406.04723](https://arxiv.org/abs/2406.04723) | IEEE Trans. Radar Systems 2024 | Radar cube from ADC → point cloud, LiDAR-supervised | RaDelft | Chamfer −77 % vs CFAR, −28 % vs the best modified deep baseline | Input is the cube, not points |
| RadarSFD, [arXiv 2509.18068](https://arxiv.org/abs/2509.18068) | ICRA 2026 (arXiv comment) | Single radar frame → LiDAR-like cloud, diffusion with a pretrained monocular-depth prior | RadarHD benchmark | "State-of-the-art" on the RadarHD benchmark (numbers not extracted) | Indoor benchmark |
| Range-image diffusion, [arXiv 2503.02300](https://arxiv.org/abs/2503.02300) | arXiv Mar 2025, "submitted to the IEEE" | Radar → range-image diffusion enhancement | public + own data, names not extracted | not extracted | — |
| RadarSim, [arXiv 2605.26328](https://arxiv.org/abs/2605.26328) | **3DV 2026** (arXiv comment) | Camera-initialised neural field → simulated Doppler radar range images | single-chip radar data | simulation, not densification | Relevant only as a route to *synthetic* radar |

Read the table in two groups. **From points** (Sless, LiCROcc, 4D-ROLLS, Radar-diffusion, R2LDM): the output is a plausible LiDAR-like layout, and the benefit shows mostly in reconstruction metrics and in classes with a lot of structure. **From the radar cube or I/Q** (Zhang, RadarHD, RaDelft, GRT): that is the GRT family, and it starts from more information.

### 4.3 What CFAR and the vendor tracker have already thrown away

| Step | What it discards | Can a learned prior recover it? |
|---|---|---|
| CFAR threshold (and onboard cluster filtering) | Weak reflectors below the local noise estimate: people, non-metallic surfaces, grazing walls. GRT's ablation: thresholding its own cube costs +31.5 % test loss, and that version still keeps the surviving cells' amplitude | **No for specific objects.** If a pedestrian never produced a detection, no model sees it. A prior can add "pedestrians often stand next to parked cars", which is a guess |
| Peak picking and clustering | Extent and shape within a resolution cell, sidelobe structure, phase | Partly: shape priors from LiDAR (cars are boxes, walls are lines) fill in plausible extent |
| Angle estimation | The angular spectrum; each detection keeps one angle. GRT's ablation: AoA instead of raw antenna data +28.0 % loss, equal to more than a 10× data cut in their words | No for the lost evidence; a prior sharpens edges |
| Vendor validity / ambiguity / "mirror" / "harmonic" flags | Returns marked invalid are not in the nuScenes file at all | No |
| Doppler | One radial velocity per point, instead of a Doppler profile. GRT's ablation: no Doppler FFT +22.5 % | No |
| Empty vs unobserved | A missing return can mean empty space or a missed detection | Only by a prior on how often CFAR misses |

What a prior *can* do: take the geometry that LiDAR labels teach (roads are flat, walls are straight, cars are 4.5 m long) and apply it to what points exist. That is exactly what the published methods do, and it is also what GRT does, since GRT is also trained on LiDAR targets. The difference is the evidence it sees. Learned densification from points therefore yields **a good-looking guess**, with errors where the radar had no information.

Evidence on how far this goes:

- nuScenes-Occupancy radar-only, IoU 21.3 vs LiDAR 34.1 (63 % of LiDAR), even with a LiDAR+camera teacher.
- 4D-ROLLS radar-only Chamfer 1.0–2.2× that of the LiDAR-input baseline ALSO-L on the same sequences.
- ColoRadar, same eval as GRT (GRT Table 5 vs the diffusion model of Zhang et al.): GRT fine-tuned on raw ADC wins 4 of 6 locations, ties 1 (EC hallways, 1.04 vs 1.04) and loses 1 (Aspen, 0.61 vs 0.51); geometric mean 0.98 vs 1.19 m. GRT's lead is largest outdoors (Longboard 2.63 vs 5.47). That compares two radar-cube methods, not points; I found no published point-based number on this eval, so a point-based gap is my guess (probably larger), not a measurement.
- GRT itself is not great in absolute terms: the released outdoor test gives 2D Chamfer mean ≈ 12.3 bins ≈ 1.07 m (repo `CLAUDE.md`). "Dense" does not mean "accurate".

### 4.4 Verdict

**On nuScenes, for our claim: wasted effort.** Three reasons: (1) it cannot produce GRT's information, only a guess of its look; (2) nuScenes is a car-mounted long-range radar with vendor-filtered points, so whatever is learned does not transfer to I/Q-1M's handheld AWR1843 and would not support the claim "raw I/Q matters", which is the value of GRT; (3) the published gains are against weaker baselines or in structured scenes.

**Under one condition it is worth a small effort:** if the question is whether *our CFAR baseline is weak because nobody densified it*. That is a fair reviewer objection to "camera + GRT beats camera + CFAR". It is better answered on our own data than on nuScenes.

### 4.5 A one-week probe (sketch only, not run)

Goal: measure how much of the gap between CFAR points and GRT a learned LiDAR-supervised densifier closes, on I/Q-1M itself so that the radar, LiDAR GT and metric stay fixed.

| Day | Step |
|---|---|
| 1–2 | From the I/Q-1M fold-fifth cubes, produce nuScenes-style point lists: CFAR detections capped to N points per frame (N = 100–300, ASSUMED to mimic nuScenes sparsity), fields (x, y, RCS, radial velocity). The repo already has `bev/cfar_to_bev.py` and the CFAR baseline. Pre-register the cap and the thresholds below |
| 2–4 | Train a small point-to-BEV densifier (a U-Net on a rasterised point map; optionally 10-frame ego-motion aggregation, which Sless found worth +12–17 % mIoU) against the clean single-frame LiDAR occupancy. No diffusion in the first pass |
| 5 | Score with the repo's Chamfer-in-metres path on the common FOV and ≤ 22.4 m. Three rows: CFAR points, CFAR + densifier, GRT occ2d |
| 6–7 | Optional: run a fixed sample of fold frames through the densifier trained with and without aggregation; write up. Optional nuScenes check on one scene only to confirm the densifier is not I/Q-1M-specific (no dataset download until Po-Lin approves) |

Pre-registered reading (my proposal, for Po-Lin to confirm): gap closed = (Chamfer_CFAR − Chamfer_densified) / (Chamfer_CFAR − Chamfer_GRT). **≥ 50 %:** a fair CFAR baseline needs the densifier and the headline must be restated. **≤ 25 %:** the information gap is real, one extra line in the paper. In between: report both.

Cost (my estimate): about one engineer-week of Claude Code time, small GPU use (a few hours of training on cached BEV tensors; **above the ~1 GPU-hour line of rule 7, so it needs OK first**), no data download, no new dataset. Risk: choosing N changes the answer, so report a sweep of N.

## 5. What I could not verify

- Sizes (GB/TB) for RADIal, ColoRadar, RaDelft, Oxford, Boreas, CRUW, nuScenes, RADIATE.
- Weather coverage for RADIal, RaDelft, VoD, Oxford, CARRADA, RADDet.
- RaDICaL: both project pages refused my fetch (HTTP 410 and 403); the access status and radar chip come from a search summary and the SDK README.
- Licences for RADIal (no LICENSE file), CARRADA data, CRUW data.
- nuScenes and Boreas websites need JavaScript; I used the papers and the devkit/pyboreas repos instead. nuScenes radar model not named in the sources I opened.
- Venues: LiCROcc, 4D-ROLLS, Radar-diffusion (Luan), range-image diffusion have no venue in the arXiv pages I opened.
- RadarSFD and the range-image diffusion paper: I did not extract their numbers.
- Whether TJ4DRadSet currently releases camera and LiDAR.
- Exact pre-CFAR processing inside the nuScenes radar firmware. I only know what the devkit fields and docstrings say.
- I did not read the K-Radar paper's tables for per-weather frame counts; the counts in `research-redirection-2026-10-13.md` were not re-checked. The paper's Table 5 does list normal, overcast, fog, rain, sleet, heavy-snow and night tags.

## 6. Sources opened this session

GRT paper: https://arxiv.org/abs/2509.12482 · GRT code: `GRT/nrdk/grt/config/transforms/radar.yaml` (main checkout, read-only).
K-Radar: https://github.com/kaist-avelab/K-Radar (README, `docs/dataset.md`, `docs/uniqueness.md`), https://arxiv.org/abs/2206.08171.
RADIATE: https://pro.hw.ac.uk/radiate/ , https://pro.hw.ac.uk/radiate/downloads , https://arxiv.org/abs/2010.09076.
RADIal: https://github.com/valeoai/RADIal , https://arxiv.org/abs/2112.10646.
ColoRadar: https://arxiv.org/abs/2103.04510 , https://arpg.colorado.edu/coloradar/.
RaDelft: https://arxiv.org/abs/2406.04723 , https://github.com/RaDelft/RaDelft-Dataset , https://data.4tu.nl/datasets/4e277430-e562-4a7a-adfe-30b58d9a5f0a/1.
RaDICaL: https://github.com/moodoki/radical_sdk (README); project and data-bank pages refused.
RADDet: https://github.com/ZhangAoCanada/RADDet · CARRADA: https://github.com/valeoai/carrada_dataset , https://arxiv.org/abs/2005.01456 · CRUW: https://arxiv.org/abs/2105.05207 , https://github.com/yizhou-wang/cruw-devkit.
Oxford Radar RobotCar: https://oxford-robotics-institute.github.io/radar-robotcar-dataset/ · Boreas: https://arxiv.org/abs/2203.10168 , https://github.com/utiasASRL/pyboreas (README, `DATA_LICENSE.md`).
VoD: https://github.com/tudelft-iv/view-of-delft-dataset (README, `docs/SENSORS_AND_DATA.md`) · TJ4DRadSet: https://github.com/TJRadarLab/TJ4DRadSet.
nuScenes: https://arxiv.org/abs/1903.11027 , https://github.com/nutonomy/nuscenes-devkit (`python-sdk/nuscenes/utils/data_classes.py`).
Newer sets: https://arxiv.org/abs/2608.30896 (Rad-R), https://arxiv.org/abs/2505.15860 (RadarRGBD).
Densification papers: the arXiv links in §4.2, with venue taken from the arXiv "Comments" field where it gave one.
Repo docs read first: `docs/paper-goal.md`, `docs/research-redirection-2026-10-13.md` (+ supplement), `docs/research-fusion-mechanisms-2026-10-12.md`, `docs/designs/baselines-clean-split.md`.
