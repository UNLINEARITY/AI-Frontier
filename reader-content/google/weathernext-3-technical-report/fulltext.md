---
id: google:weathernext-3-technical-report
title: WeatherNext 3: Increasing Resolution and Performance of Global Weather Models with Raw Observations
source_url: https://arxiv.org/abs/2609.03582
source_sha256: 111cd32ff40ca75dcb2a765d70865b8d74fecb22defe7b2f018860383e978c89
ocr_sha256: 7a87f6b2a4490458a642b0333a8e9811e8c403d2b060f99e06e762968b7a8442
---

# WeatherNext 3: Increasing resolution and performance of global weather models with raw observations

Stephan Rasp $^{1*}$, Boris Babenko $^{2*}$, Dominic Masters $^{1*}$, Andrew El-Kadi $^{1*}$, Samier Merchant $^{2*}$, Guy Shalev $^{1*}$, Ilan Price $^{1*}$, Fred Zyda $^{2}$, Remi Lam $^{1}$, Sasha Shysheya $^{1}$, Matthew Willson $^{1}$, Stratis Markou $^{1}$, Shreya Agrawal $^{1}$, Suhani Vora $^{1}$, Mohammed Alewi Hassen $^{1}$, Sunny Mak $^{1}$, Tom R. Andersson $^{1}$, Megan Bela $^{3}$, Akib Uddin $^{2}$, Nofar Peled Levi $^{1}$, Ben Gaiarin $^{1}$, Ferran Alet $^{1*}$, Aaron Bell $^{2}$, Peter Battaglia $^{1}$ and Alvaro Sanchez-Gonzalez $^{1*}$ $^{*}$ Equal contribution, $^{1}$ Google DeepMind, $^{2}$ Google Research, $^{3}$ Google

State-of-the-art AI weather models have shown impressive medium-range forecast skill and computational efficiency, but suffer two key shortcomings: their forecasts have lower spatial and temporal resolution than the best physics-based models and they are exclusively initialized with and trained on analysis data. As a result, they cannot directly make use of observations, and any biases in the analysis are inherited by the forecast. WeatherNext 3 addresses these shortcomings and establishes a new state-of-the-art for probabilistic medium-range forecasting skill. First, WeatherNext 3 generates new forecasts every hour (rather than every 6 hours like traditional global models) by ingesting low-latency geostationary satellite data. Second, WeatherNext 3's temporal and spatial resolution are on par with physics-based global models, with hourly time steps and $0.1^{\circ}$ resolution for single-level variables, including solar radiation and cloud cover. Third, WeatherNext 3 moves beyond traditional analysis variables by learning to predict satellite-derived precipitation estimates, as well as tropical cyclone and station observations. Modelling sparse station data allows WeatherNext 3 to make 2m temperature and dewpoint predictions at any location and time, conditioned on local geographical features, with substantially lower error than competing global models, even when evaluated against unseen stations. Together, WeatherNext 3's capabilities move operational AI-based weather forecasting beyond emulating the traditionally distinct stages of data assimilation, forecasting and post-processing, which helps to further push the frontier of performance and granularity for global weather prediction.

## 1 Introduction

AI weather models are revolutionizing weather forecasting, surpassing traditional models on many measures of skill, while also being faster and cheaper to run (Lam et al., 2023; Bi et al., 2023; Rasp et al., 2024; Price et al., 2025; Kossaifi et al., 2026). Several AI models now run operationally and are gaining widespread adoption (Alet et al., 2026; Lang et al., 2026). So far, most state-of-the-art global AI models have been initialized with and trained against (re-)analysis data, which are gridded estimates of the state of the atmosphere produced by assimilating a wide range of observations using a traditional numerical weather prediction (NWP) model (Hersbach et al., 2020; Soci et al., 2024).

Analyses have proven very effective for training AI models, but have shortcomings that are inherited by models trained exclusively on this data. First, analyses have known biases, particularly for key variables like precipitation or surface temperature (Lavers et al., 2022; Liu et al., 2024). Second, global operational analyses are only produced every 6 hours, assimilating observations up to 3 hours past the analysis date. Combined with a 3 hour latency in producing and publishing the analysis, this means that the most recent analysis state is always between 6 and 12 hours stale (ECMWF, 2026b). Third, some observations, such as those coming from geostationary satellites, are only indirectly assimilated (Lean and Bormann, 2023), resulting in a loss of information.

![](images/531d7045c93ad962c2eda4ccd4bd8ba488297cdc3372d917d52e797411cb580e.webp)  
Figure 1 | Model overview. Schematic showing the different input and output modalities, and spatiotemporal resolutions of WeatherNext 3 (WN3). WN3 takes two sources of input: (a) two analysis frames (6 hours apart), with an operational latency of 5 hours, and (b) the 12 most recent geostationary satellite mosaic frames, which are available every hour and the most recent of which has an operational latency of just under 1 hour. Analysis inputs are $0.1^{\circ}$ resolution for a subset of key atmospheric variables and surface variables, and $0.25^{\circ}$ for other variables. WN3 predicts precipitation, surface variables and some atmospheric variables at hourly temporal resolution, with the remaining variables predicted in 6 hour timesteps. WN3's station output head predicts 2m temperature and 2m relative humidity at arbitrary spatial and temporal resolution (i.e. is continuously query-able in space and time). WN3 also produces off-grid sparse or tabular cyclone predictions at 6-hourly temporal resolution.

There has been a growing interest in directly leveraging observational data in AI weather models to address these shortcomings. This was first done in regional models that ingest and predict observational data directly (Sønderby et al., 2020; Ravuri et al., 2021; Andrychowicz et al., 2023; Zhao et al., 2024, 2026). Such models have proven particularly successful at precipitation nowcasting but, because of their limited spatial context, are restricted to short-range prediction. More recently, there has also been emerging research into AI-based global data assimilation, either going from observations to analysis (Vaughan et al., 2024; Ni et al., 2025; Gupta et al., 2026; WindBorne Systems, 2026), or directly from observations to predicted observations (Pinnington et al., 2026). Results are promising, but so far most global models are not operational or have a lower spatial resolution than traditional NWP systems. We recently published WeatherNext-Cyclones (Alet et al., 2026), which combines training on global analysis with observation cyclone data, resulting in a new state-of-the-art in operational tropical cyclone prediction during the 2025 hurricane season (Cangialosi and Martinez, 2026).

WeatherNext 3 (WN3) further builds on these ideas by directly ingesting and predicting raw observations, setting a new state-of-the-art on analysis and observation benchmarks. Specifically:

\- WN3 produces a new forecast every hour, ingesting the latest geostationary satellite imagery.

\- WN3 produces hourly, 0.1° output of all single-level variables including variables that were not available in WeatherNext 2 (WN2), such as solar radiation and cloud cover.

\- WN3 is trained to predict global hourly precipitation products derived from satellite data.

\- WN3's station head makes geographically-informed predictions of 2m temperature and dewpoint at any location on the globe, and any point in time, as opposed to predefined grid points and time steps in traditional models.

\- WN3 substantially improves the $0.25^{\circ}$ analysis and cyclone specific forecasts of WeatherNext 2 Cyclones (Alet et al., 2026).

WeatherNext 3 is running operationally. For more information on how to access the forecasts, see https://deepmind.google/science/weathernext/.

## 2 WeatherNext 3

### 2.1 Problem formulation.

The weather forecasting problem we address is to learn a distribution over future weather trajectories conditional on analysis and recent observations. The atmosphere at time t and spatial location s is represented by a set of N spatio-temporal fields (indexed by i),

$$
\mathbf {W} _ {t} = \left\{f _ {i} (s, t): \mathcal {S} _ {i} \times \mathcal {T} _ {i} \to \mathcal {V} _ {i} \right\} _ {i = 1} ^ {N},\tag{1}
$$

where each field $f_{i}$ denotes a physical variable over a continuous or discrete spatial domain $S_{i} \subseteq S^{2}$, continuous or discrete time subset $T_{i} \subseteq R$, and value space $V_{i}$. Whereas WN2 was exclusively modelling a single data modality, namely analysis variables at $0.25^{\circ}$, WN3 has several modality groups, within which individual variables and vertical levels are separate fields sharing a common spatial grid and temporal cadence (Table 1).

We seek to learn the conditional distribution

$$
p \left(\mathbf {W} _ {(0, T ]} \mid \mathbf {W} _ {\leq 0}\right)\tag{2}
$$

over weather trajectories from the present to lead time T, where subscripts denote continuous-time intervals. We discretise the forecast into $T/\Delta$ outer steps of width $\Delta = 6$ h. Modelling the atmosphere as a 2nd-order Markov process, the trajectory distribution factorises as

$$
p \big (\mathbf {W} _ {(0, T ]} \big | \mathbf {W} _ {\leq 0} \big) = \prod_ {t = 0} ^ {T / \Delta - 1} p \big (\mathbf {W} _ {(t \Delta , (t + 1) \Delta ]} \big | \mathbf {W} _ {((t - 2) \Delta , (t - 1) \Delta ]}, \mathbf {W} _ {((t - 1) \Delta , t \Delta ]} \big).\tag{3}
$$

Each factor predicts the weather over a $\Delta$ -wide window given the two preceding windows. Because some fields $f_{i}$ have temporal supports finer than $\Delta$ (e.g. hourly single-level analysis fields or precipitation estimates), the model simultaneously predicts different weather time steps within each window by treating each inner time step as its own variable.

Some of the fields are modelled as autoregressive: these are fed back as input to the next step. The remainder are target-only: predicted but not re-ingested (Table 1). This detail is omitted from the simplified mathematical formulation above to avoid clutter in the exposition.

### 2.2 Key features.

WN3 is based on an encode-process-decode architecture and leverages the Functional Generative Networks (FGN) approach which already underpins WN2 (Alet et al., 2025). It produces 15-day 64-member ensemble forecasts, where individual members are sampled by injecting noise into the model. The training objective is to minimize the marginal (i.e. per-modality, per-level, per-location and per-time step) continuous ranked probability score (CRPS). WN2 used this approach to achieve state-of-the-art probabilistic medium-range weather prediction at $0.25^{\circ}$ spatial and 6 hourly temporal resolution. ECMWF's AIFS ENS (Lang et al., 2026) uses a related approach with some architectural and loss differences. WN3 extends this framework and scales up the training with respect to WN2 (see Figure 1). This section describes the key features of WN3; for details refer to Section A.1.

Multiple data modalities and resolutions. WN3 natively handles data modalities with different spatial resolutions, temporal cadences and operational latencies. Architecturally, different spatial resolutions (such as $0.25^{\circ}$ and $0.1^{\circ}$ grids) are handled by separate encoders and decoders that map the data from its native resolution to the shared icosahedral processor mesh and back again. This design allows each modality to interact at its natural resolution without requiring all data to be regridded to a common grid. At the same time, it also enables dynamics to be propagated on the processor mesh independently of the native data resolution or data availability.

To fill in the intermediate hourly frames of the 6 hourly outputs, WN2 learned a separate $6h \rightarrow 1h$ upsampler model with the same architecture but different parameters $^{1}$. In contrast, WN3 predicts hourly temporal resolutions directly, making it a native feature of the model.

1 https://developers.google.com/weathernext/guides/model-specs-vmg

Observational input and hourly initialization. Leveraging its multimodal capabilities, WN3 now ingests geostationary satellite data directly, in addition to analysis. Because satellite data is available more frequently than the 6 hourly HRES analysis, we can generate a new forecast every hour (Section 2.3). We find that this rapid refresh yields skill improvements at short lead times, particularly for fast-evolving variables like precipitation (Section 4.3).

Continuous output in time and space via latent interpolation. To model sparse, i.e. non-gridded data sources, such as in-situ surface observations, we decode predictions as a continuous query. This is done by interpolating the $0.1^{\circ}$ latent to the specific sparse observation location and combining it with relevant metadata, namely the exact station elevation, whether it is a land (station) or sea (buoy or ship) observation and the relative time offset to the outer 6 hour time step (Section A.1), before making the 2m temperature and dewpoint predictions. Since the output head is trained globally and metadata can easily be obtained for any location on Earth, this allows WN3 to make predictions at any arbitrary location and time at inference. In production inference and for evaluation in this paper, we create predictions at a $0.05^{\circ}$ grid and at hourly intervals. Technically, it would be possible to make predictions at precise station locations, however, in practice this only made a marginal difference in our evaluations.

WeatherNext 3: Increasing resolution and performance of global weather models with raw observations

<table><tr><td>Dataset</td><td>Variables</td><td>Time period</td><td>Spatial resolution</td><td>Temporal resolution</td></tr><tr><td colspan="5">Inputs</td></tr><tr><td>ERA5</td><td>13 pressure levels: z, t, q, u, v, wSingle-level: 2t, 2d, 10u, 10v, 100u, 100v, msl, sst, tcc, hcc, mcc, lcc</td><td>1959-2015</td><td> $0.25^{\circ}$ </td><td>6h</td></tr><tr><td>HRES-fc0-5</td><td>Same as ERA5</td><td>2016-2023/26*</td><td> $0.25^{\circ} + 0.1^{\circ}$ (Single-level variables)</td><td>6h</td></tr><tr><td>Geostationary satellite mosaic</td><td>11 channels</td><td>2016-2023/26*</td><td> $0.1^{\circ}$ </td><td>1h</td></tr><tr><td>Sparse decoder metadata</td><td>Elevation, land/sea mask</td><td>static</td><td>sparse training /  $0.05^{\circ}$  inference</td><td>static</td></tr><tr><td>Forcings</td><td>Elapsed year progress, local time of day, tisrLand/sea mask, geopotential at surface</td><td>deterministicstatic</td><td>global +  $0.25^{\circ} + 0.1^{\circ}$  $0.25^{\circ} + 0.1^{\circ}$ </td><td>6h + 1h (tisr)static</td></tr><tr><td colspan="5">Targets</td></tr><tr><td>ERA5</td><td>13 pressure levels: z, t, q, u, v, wSingle-level: 2t, 2d, 10u, 10v, 100u, 100v, msl, sst, tcc, hcc, mcc, lcc, cdir†, fdir, ssrd, tp</td><td>1959-2015</td><td> $0.25^{\circ}$ </td><td>6h + 1h (single-level variables; 300/500 hPa t/z; 1000hPa u/v)</td></tr><tr><td>HRES-fc0-5</td><td>Same as ERA5</td><td>2016-2023/26*</td><td> $0.25^{\circ} + 0.1^{\circ}$ (single-level variables)</td><td>6h + 1h (single-level variables; 300/500 hPa t/z; 1000hPa u/v)</td></tr><tr><td>Geostationary satellite mosaic</td><td>11 channels</td><td>2016-2023/26*</td><td> $0.1^{\circ}$ </td><td>1h</td></tr><tr><td>PARDIG</td><td>1h precipitation accumulation</td><td>1999-2023/26*</td><td> $0.1^{\circ}$ </td><td>1h</td></tr><tr><td>IMERG</td><td>1h precipitation accumulation</td><td>2000-2023/25*</td><td> $0.1^{\circ}$ </td><td>1h</td></tr><tr><td>Surface observations</td><td>2t, 2d</td><td>2016-2023/26*</td><td>sparse training /  $0.05^{\circ}$  inference</td><td>1h</td></tr><tr><td>Cyclone data</td><td>Existence, minimum pressure, maximum wind, radius of max wind, wind quadrant radii at three wind speeds</td><td>1979-2023/26*</td><td> $0.25^{\circ} \rightarrow \text{table}$ </td><td>6h</td></tr></table>

Table 1 | Table of model inputs and targets. See Section A.3 for a list of variable abbreviations. Newly added features with respect to WN2 highlighted in bold. (\*) Model trained until the end of 2023 for 2024 evaluations. Production model trained until June 30 2026. (†) Note that while WN3 was trained to output cdir as one of its output variables, during development it was observed that skill for this variable was an outlier and substantially worse than expected. We thus do not make WN3 cdir forecasts available operationally, and so do not include evaluations thereof in this paper.

Scaling model size and multi-stage training curriculum. WN3 increases the latent size from 768 to 1024 and the mesh transformer depth from 24 to 32 layers with respect to WN2. To fit this larger model on available accelerators, we introduce spatial sharding of the processor mesh and grid-to-mesh and mesh-to-grid gather/scatter operations (Section A.1). Further, we modify the training curriculum by progressively increasing resolution from $1^{\circ}$ to $0.25^{\circ}$ to $0.1^{\circ}$, followed by a frozen finetuning stage for the sparse station head. We also make use of ERA5 dating back to 1959 (from 1979 for WN2) and all of its hourly initializations. See Section A.1.3 for a detailed list of training stages including which data modalities are added at which stage.

Epistemic dropout. WN3 uses functional perturbation ensembles (Alet et al., 2025) to capture both aleatoric and epistemic uncertainty. Aleatoric uncertainty is modelled by perturbing the normalisation layers with a low-dimensional noise vector. In WN2, epistemic uncertainty was modelled with deep ensembles by training 4 independent model seeds. WN3 only uses 2 seeds, but adds epistemic dropout.

Dropout has been successfully used as a model perturbation during CRPS training to capture aleatoric uncertainty (Cachay et al., 2026; Diaconu et al., 2026). Epistemic dropout instead builds on the framing of dropout as sampling from an exponential family of networks (Gal and Ghahramani, 2016), and combines it naturally with our aleatoric uncertainty training. During inference, the dropout mask is independently sampled for each ensemble member and time step. During training, however, a single dropout mask is sampled and shared across ensemble members for that step. This prevents the samples from exploiting dropout variance, and instead effectively trains one of the dropout subnetworks. This naturally expands the spread of evaluation samples relative to training, compensating for the fact that the model learns to calibrate its ensemble spread based on its training skill, which in practice is better than its evaluation skill. Given the increased model capacity and smaller number of model seeds, this proved important in preserving ensemble spread.

### 2.3 Model inputs and targets

A list of all data used in WN3 is provided in Table 1.

Atmospheric analysis. We use a combination of ERA5 (Hersbach et al., 2020) and HRES (ECMWF, 2023) for training WN3. In prior work, we used HRES-fc0 which is available 6 hourly. For hourly initialization and hourly targets we use the most recent HRES forecasts in-between the 6 hour intervals. This is denoted as HRES-fc0-5 throughout the text. For the 1° and 0.25° training stages, we use ERA5 from 1959 to 2015, and HRES-fc0-5 from 2016 onward. For the 0.1° variables, we train exclusively on HRES-fc0-5 starting in 2016 (details in Section A.1.3). Note that the model treats the 0.25° analysis (3D and single-level fields) and the 0.1° analysis (only single-level fields) as separate modalities. Single-level variables are predicted at hourly temporal resolution as separate channels with time offsets {-5, -4, -3, -2, -1} h relative to the 6-hourly analysis prediction. In addition, some pressure level 0.25° variables (300/500 hPa t/z; 1000hPa u/v) are also predicted at hourly resolution.

For the model used throughout most of the evaluations in this paper, we train until the end of 2023. For the production model, we train until June 30 2026. ECMWF released a new model cycle (50r1) on May 12 2026 $^{2}$. To provide WN3 with as much data of the new cycle as possible, we also use the experimental 50r1 data available from January 20 to May 11 2026.

2 https://www.ecmwf.int/en/newsletter/185/earth-system-science/upgrade-ifs-cycle-50r1

Geostationary satellite mosaics. WN3 uses an 11-channel 0.1° hourly mosaic of geostationary satellite imagery produced by combining data streams of several satellites (Section A.3). Geostationary satellites cover the infrared and visible spectrum, providing important information on water vapor, temperature and the location of clouds. Our mosaic has an operational latency of roughly 1 hour, giving us data which is at least 5 hours more recent than the most recent analysis. To exploit this we feed geostationary satellite data with time offsets $\{0, 1, 2, 3, 4, 5\}$ h with respect to the analysis state to the model. In order for the model to be able to propagate this information over many rollout steps, we predict the geostationary channels autoregressively.

As an example of how these time offsets play out in practice, at 14 UTC, the latest geostationary mosaic is from 13 UTC, so the model input contains data from $\{08, 09, 10, 11, 12, 13\}$ UTC. The latest available HRES analysis at this point is from 06 UTC, so we input the 2h HRES forecast, valid at 08 UTC.

Precipitation estimates. In addition to analysis precipitation, which was the sole precipitation product predicted by WN2, we added two additional, more specialized precipitation products to WN3: a novel experimental precipitation estimate, called PARDIG, that is based on a separate AI model trained to predict sparse space-borne radar data from the GPM core observatory $^{3}$; and the 'Final' version of NASA's Integrated Multi-satellitE Retrievals for GPM (IMERG), a widely used global precipitation product (Huffman et al., 2023). Our internal analysis shows that PARDIG matches independent observations from ground-based radar and rain gauges more closely than IMERG. Nevertheless, due to the popularity of IMERG we include IMERG-based predictions as well. Both products have a spatial resolution of $0.1^{\circ}$. PARDIG is available from 1999, while IMERG availability starts in June 2000 (currently IMERG Final is only available until September 2025). See Section A.3 for a detailed description of both products.

3 https://gpm.nasa.gov/missions/GPM/core-observatory

In-situ surface observations. We combine three surface observation datasets for model training, starting in 2001: METAR and Mesonet (both from MADIS $^{4}$ ) and ICOADS (Freeman et al., 2017). METAR is a set of roughly 5,000 airport weather stations, while Mesonet is a collection of high-density regional station networks, primarily in Europe and North America. The number of Mesonet stations changes with time. In 2024, it was roughly 15,000. ICOADS is a dataset of ship and buoy measurements. The quantity of observations fluctuates greatly over time but, on average in 2024, they number around 3000 per hour. See Section A.3 for more details. We hold out a random but temporally consistent 5% of METAR and Mesonet stations from training, which we can then use for independent evaluation of spatial generalization. The station head is trained to predict 2m temperature and dewpoint. 10m wind speed observations are used for evaluation only.

4 https://madis.ncep.noaa.gov/

Figure A.1 highlights the substantial gaps in spatial coverage of surface in-situ observations. As a result we noticed strong biases in our model predictions in sparsely observed, out-of-distribution areas, such as the Andes or Himalayas, and some high-latitude ocean regions. To alleviate these issues, we add "pseudo-station" data by randomly sampling 2,000 locations per hour and filling these with interpolated values from the corresponding variable in ERA5 or HRES-fc0-5. This did not result in a degradation of the predictions when evaluated against hold-out stations but greatly reduced biases.

Tropical cyclones. Our model directly learns to predict the existence, position and attributes of tropical cyclones, as done in Alet et al. (2026). We similarly convert centre positions, maximum sustained wind speeds $V_{max}$, and 34/50/64-knot wind radii from the International Best Track Archive (IBTrACS, Knapp et al., 2010) into discrete gridded targets. We make only very minor modifications to this process, documented in Appendix A.3.8. Additionally, we interpolate IBTrACS to hourly resolution before griddification to obtain cyclone targets for training with hourly initializations.

## 3 Evaluation methodology

Our evaluation philosophy is to identify the current state-of-the-art model for each task and to use this as a primary baseline for our scorecards. This follows our previous work (Price et al., 2025; Alet et al., 2025, 2026). Since WN3 has an extended set of capabilities, no single baseline model covers all evaluations. Similarly, for each task we identify the appropriate independent ground truth(s) against which to evaluate. When dealing with different forecast resolutions, we interpolate lower resolution forecasts to the ground truth resolution. While this introduces some subtleties, we believe that this ultimately is the best representation of actual forecast skill. Evaluations are done for the full year of 2024, using a model trained until the end of 2023, except for the real-time evaluation, which uses a model trained until June 30 2026. Aside from the latency-adjusted evaluation, all reported lead times are relative to nominal initialization (e.g. for WN3 this corresponds to the nominal time of the input analysis).

### 3.1 Ground truths

Analysis. To evaluate the $0.25^{\circ}$ and $0.1^{\circ}$ analysis predictions we use HRES-fc0 as ground truth, which is also what WN3 is initialized from. One exception is the evaluation of AIFS ENS, for which we use the AIFS ENS control fc0 as ground truth, which derives from the same raw data as HRES-fc0 but has differences in interpolation (see Section A.3 for details). We note that ECMWF typically evaluates against HRES-an, which involves an additional post-processing step that mainly affects surface temperature. Evaluating directly against weather stations as an independent ground truth allows us to bypass this ambiguity. Given the absence of hourly HRES-fc0 and HRES-an, we can only evaluate WN3's hourly analysis forecasts against HRES-fc0-5, which is done for $\leq 2$ day lead times in Figure A.3.

Weather stations. We use the set of METAR and Mesonet stations not seen during training for independent evaluation. To be consistent, this also applies to wind speed measurements, which were not explicitly used for training. We use bilinear interpolation to go from model grid to station location. This also applies to the WN3 station head predictions which were queried at a $0.05^{\circ}$ grid and then interpolated. Using the nearest grid point led to worse results, with bigger differences for the coarser forecasts. Following ECMWF, for 2m temperature we apply a lapse rate adjustment to account for differences between the model grid and station elevation (Ingleby, 2015). However we only apply this to $0.25^{\circ}$ and $0.1^{\circ}$ forecasts. For our $0.05^{\circ}$ station head predictions, we only saw a negligible effect on metrics and decided to show the raw scores. We also evaluate relative humidity, which is computed from the temperature and dewpoint forecasts and observations.

Precipitation. We evaluate against three precipitation ground truths: IMERG Final, the Multi Radar Multi Sensor (MRMS) Quantitative Precipitation Estimate Pass-2 product (Smith et al., 2016) and rain gauges. Evaluating against a range of independent precipitation products is important since no single product is perfect and they disagree a fair amount (Moazami and Najafi, 2021). By choosing three datasets with different trade-offs, we aim to provide a representative picture of precipitation forecast performance.

IMERG provides a precipitation estimate based on data from the GPM satellite constellation. It has the benefit of being available globally at $0.1^{\circ}$ resolution. However, for WN3 it is not an independent ground truth since IMERG is used as a model target. This naturally applies to the IMERG output head but could also indirectly influence the PARDIG head since both are co-trained end-to-end. Note that IMERG Final is unavailable for the real-time evaluation.

MRMS is primarily based on ground radar in the contiguous United States. The Pass 2 precipitation product is additionally calibrated against rain gauge measurements. MRMS is considered a high-quality dataset, more accurate than e.g. IMERG, with the obvious downside of limited geographic coverage. MRMS natively has a resolution of $0.01^{\circ}$. For computational reasons we subsample to $0.05^{\circ}$ for evaluation.

Rain gauges are yet another independent data source. We obtain quality controlled rain gauge data from Synoptic's derived precipitation service $^{5}$. Rain gauges provide reliable observations, yet suffer, just like weather stations, from an unequal global distribution (Figure A.1). For all evaluations against rain gauges the predictions were interpolated bilinearly to the station locations.

5 https://synopticdata.com/

### 3.2 Baselines

WeatherNext 2. For analysis evaluation, our key baseline is WeatherNext 2 (WN2, Alet et al., 2025) which represents the previous state-of-the-art in probabilistic medium-range forecasting. For the 2024 evaluations, we use a model version that has been trained until the end of 2023. For the real-time evaluation we use the publicly available WeatherNext 2 forecasts, which are based on a model trained until the end of 2025.

ECMWF ENS. ENS has long been the gold standard in physics-based, ensemble medium-range prediction. Here we use ENS primarily as a baseline for variables not available in WN2. ENS has a resolution of $0.1^{\circ}$. We downloaded different subsets of ENS forecasts from different sources, and have noticed some discrepancies in performance depending on the source (see Section A.3.1 for details). This slightly penalizes ENS in some evaluations. However, since the gap between ENS and the AI-based models is generally quite large, we do not expect this to affect the key conclusions of our evaluations. For the real-time evaluations we use data from the ECMWF open-bucket available at $0.25^{\circ}$. This is clearly denoted in the legends and captions.

ECMWF AIFS ENS v2. AIFS ENS (Lang et al., 2026) is another strong global AI-weather model. It has been upgraded to v2 on May 12, along with the switch to the 50r1 cycle (ECMWF, 2026a). AIFS ENS consists of 50 members initialized from the perturbed ENS initial conditions, plus a control member initialized from the unperturbed initial conditions. For our real-time evaluation we use data from the ECMWF open-bucket that has been regridded from AIFS ENS's native N320 reduced Gaussian grid to $0.25^{\circ}$. Note that an hourly interpolation model was recently released for AIFS (Ingstad et al., 2026). However, these forecasts are not yet readily available, so we were not able to evaluate them.

### 3.3 Metrics

We use the continuous ranked probability score (CRPS, Ferro et al., 2008) as our main evaluation metric. Lower CRPS values indicate better forecasts. See Section A.2.1 for details.

Precipitation evaluation. Precipitation evaluation is a complex topic without a single agreed-upon best score to determine the "best" precipitation forecasts. CRPS serves as our lead metric, similar to ECMWF's headline metrics (Haiden et al., 2025). To measure probabilistic skill at different precipitation rates, we additionally use the Brier Score (Glenn et al., 1950). Note that we cap our evaluations at moderate accumulations of $4\mathrm{mm} / 6\mathrm{h}$. For more extreme values, true positives become very sparse, making reliable evaluation difficult. For this reason, we leave the evaluation of extreme precipitation for future work. We also compute reliability diagrams (Murphy and Winkler, 1977), which measure how well predicted probabilities correspond, on average, with the actual occurrence frequency of events. Well calibrated forecasts should lie on the 1:1 line. Forecasts below the diagonal represent underdispersive, overconfident forecasts. Finally, to assess precipitation skill for larger spatial regions, we use a pooled version of CRPS, where we either compute the score for the average or maximum values in a given region. This is similar to the pooled evaluations in Price et al. (2025) and Alet et al. (2025) but the pooling method differs slightly (Section A.2.2).

Latency-adjusted evaluation. WN3 produces a new forecast every hour, increasing update cadence and reducing operational forecast age compared to conventional models that run on 6-hour cycles. To quantify the skill improvement enabled by this higher frequency, we evaluate precipitation performance against an identical model constrained to 00/06/12/18 UTC initializations (denoted "6-hourly inits" in Figure 4c). Here, rather than looking at lead times relative to nominal initialization time, we look at operational lead times, where t = 0 denotes the time at which the forecast is operationally available. We assume a latency of 7 hours (6 hours for raw input availability plus ≤1 hour for model execution and dissemination) for WN3.

For example, consider an operational lead time of 2 hours at a decision time of 16 UTC (targeting valid time 18 UTC). The most recent WN3 forecast has a nominal initialization at 09 UTC (which takes as input HRES-fc3 initialized at 06 UTC, as well as geostationary satellite mosaics at 09 through 14 UTC), so the operational lead time of 2 hours corresponds to the model's nominal lead time of 9 hours. On the other hand, assuming 6-hourly initializations, the most recent forecast has a nominal initialization at 06 UTC, requiring a nominal lead time of 12 hours to target valid time 18 UTC. In this example, therefore, the hourly-initialized WN3 has a 3 hour advantage.

Cyclones evaluation. For our cyclones evaluation we evaluate against the IBTrACS database as ground truth (Knapp et al., 2010; Gahtan et al., 2024). WN3 and WN2 are both global models, so our evaluation includes cyclones from all basins. Following the evaluation protocol of Alet et al. (2026) and the National Hurricane Center verification report (Cangialosi and Martinez, 2026), we: (i) perform a homogeneous evaluation, whereby we only include a datapoint if both WN3 and WN2 predict it, and it also exists in the ground truth; (ii) include only datapoints where the cyclone nature was classified as tropical or subtropical, excluding disturbances, extratropical and unclassified systems. In addition, we account for the 6-hour lateness of the models' forecasts by performing the same 'earlification' process from Alet et al. (2026), taking the forecast initialized from the previous 6-hour cycle, and applying a correction term to it based on operationally available TCVitals data (NCEP, 2025).

## 4 Results

WN3 shows state-of-the-art performance across a variety of ground truths. In this section, we first focus on evaluations spanning a full year, 2024, starting with analysis scorecards, followed by evaluations against observational targets: weather stations, precipitation and tropical cyclones. Then, to evaluate the skill of our operationally running model version against baselines such as AIFS ENS, we show evaluations for a 6 week period in 2026. Finally, we discuss evaluations of the spatial-joint forecast distribution and artifacts in the model output.

(a) CRPS scorecard vs WN2: Upper-level variables @0.25°  
![](images/abcfc056b566a4484d77f823a86805ee53e89c6269aad621847b10ae580b3528.webp)

(b) CRPS scorecard vs WN2: Single-level variables @0.1°  
![](images/e31ece2ab13b59b8a4168d108a59934050d228a77e892b3a5cc74177ff81e2bb.webp)  
(c) CRPS scorecard vs ECMWF ENS: Single-level variables @0.1°

![](images/b3fc82f3b8ab963db0064125eb2868e2bb04378b835375e06c288ac95d6952a3.webp)  
Figure 2 | Analysis results. (a) Upper-level CRPS scorecard comparing WN3 to the previous state-of-the-art model WN2 at 0.25°. Blue squares indicate improvement. (b) Single-level variable CRPS scorecard of WN2 vs WN3 evaluated at 0.1°. WN2 forecasts were interpolated bilinearly. (c) Scorecard of variables not in WN2 against ECMWF ENS at 0.1°. The ground truth for (a), (b) and (c) is HRES-fc0. All scores computed for 00/12 UTC initializations in 2024.

### 4.1 Analysis evaluation

WN3 outperforms the previous state-of-the-art global weather model WN2 on a majority of upper-level targets (Figure 2a). Particularly large improvements can be seen for mid-to-upper-level humidity which hints at the additional information provided by the geostationary satellite imagery. For single-level variables, we evaluate against 0.1° data, which WN3 directly predicts, while we bilinearly interpolate the 0.25° WN2 forecasts. WN3 outperforms WN2 across all surface variables, with the largest improvements seen for 2m temperature (Figure 2b). WN3 still outperforms WN2 when only evaluated on common (0.5°) grid points, albeit by a smaller margin (Figure A.2). This shows that the improvement comes from both better general model skill and increased resolution. Comparisons against ENS show even larger improvements (Figure A.2). For variables that were not available in WN2, we use ENS as our primary baseline (Figure 2c). Here as well, WN3 shows substantial improvements in CRPS skill across all variables. Note that for cumulative variables (ssrd and fdir) we are using the 6h WN3 variables for this evaluation (Section A.1.1).

CRPS against held-out METAR stations  
![](images/9ce0361f7e9f881eb59a0a608c04ee8bc873e36d0d2691b6a3c615da6486c445.webp)

![](images/c31e86a9e916d84cfc00d939ee27a2e5de97e0d210974da36cf0b0d4cfd83a54.webp)

![](images/2320bf5b13cf5ef5e283e0dac0ef5217840372e9168978c7a6e86540e704ac68.webp)  
Figure 3 | Station evaluation results. CRPS of 2m temperature, 2m relative humidity and 10m wind speed computed against METAR weather stations that have not been used during training. WN3 station head forecasts were queried at $0.05^{\circ}$. All forecasts were bilinearly interpolated to the station locations. $0.25^{\circ}$ and $0.1^{\circ}$ 2m temperature forecasts are lapse-rate adjusted (see Section 3.1). All scores computed for 00/12 UTC initializations in 2024. For visual clarity, lines were smoothed with a 24 hour running average.

The only noteworthy exceptions to WN3's superior performance on analysis forecasting are the 6h (and occasionally 12h) lead times for a subset of variables. Further research and ablations are needed to definitively understand the causes of this phenomenon. However, we note that due to the roughly 7h latency in global forecast systems, nominal 6-hour forecasts are never actually used operationally, and so 6h performance has little effect in practice.

The medium-range improvements of roughly $5\%$ on upper-level variables with respect to WN2 approximately translate to 6 hours of additional forecast lead time at the same level of skill. Traditionally, weather forecast skill has progressed by one day of forecast skill per decade (Bauer et al., 2015). This improvement over WN2, published a bit more than a year ago, demonstrates the continued accelerated pace of progress enabled by AI-weather models. However, one of WN3's major contributions is to go beyond a pure focus on analysis-based medium-range skill towards observations.

### 4.2 Weather station evaluation

Evaluation against global METAR weather station data shows that WN3's station head predictions have substantially smaller error compared to analysis-based forecasts (Figure 3, and Figure A.4 for evaluation of hourly lead times $\leq 2$ days). For short lead times, the station head improves CRPS for $2\mathrm{m}$ temperature by up to $30\%$ compared to WN2 and $40\%$ compared to ENS. Similar improvements with respect to ENS hold for $2\mathrm{m}$ relative humidity (WN2 does not predict $2\mathrm{m}$ dewpoint temperature). All evaluations shown here are based on stations not seen during training. The station head does overfit to training stations but only by a few percent, indicating strong spatial generalization (Figure A.5).

The WN3 0.1° analysis predictions also show strong performance, demonstrating the benefit of increased resolution. For 10m wind speed, WN3 leads to a 5% reduction in CRPS at early lead times. Note that because of the noise in the wind speed observations, the base error is quite high compared to the increase in the forecast error with lead time.

As mentioned in Section 3.1, we apply a lapse rate-adjustment to the $0.25^{\circ}$ and $0.1^{\circ}$ 2m temperature predictions. This improves the coarse forecasts the most. For our $0.05^{\circ}$ station head predictions, however, this additional post-processing turned out to be unnecessary, which highlights the ability of WN3 to combine traditionally separate stages of the weather forecasting pipeline into a single model.

(a) CRPS against precipitation ground truths

![](images/5171efe5612ffe4115f93a51c6ba0732861115b3c99594ecc29579d5c1081c8a.webp)

![](images/ebd548470c3f406777834bd73c326601329adb3a3a9e0183c5aaaf0ba0f82903.webp)  
(b) Brier Score scorecard vs WN2

![](images/d808e280cb5e7c8e106e05cfc2e648dc0b2e20d37e244e1e406d8dfe0143c46c.webp)  
(c) Hourly initializations: IMERG (1h) ground truth

![](images/9d64f60def9008db0b89a8be98d3735cdc78febe8d6fdf3fe2b5c7811e26a010.webp)

![](images/f3d830741fda386146068aad810764b8eb217d346cad9308282a822e9c5fb9ac.webp)

(d) Reliability diagrams evaluated against IMERG (6h)  
![](images/34082415b755010b0b349f9426bd7cab4db916f4208522f19a58c101d50c64f2.webp)

![](images/c28b2e8d0a739d179f14538dccfdb5eec42c760424c5bc10fe89303636300974.webp)

![](images/6da5411a0b0f6d785c59bd6ab398165566fac38a87fcc321bac0f3b06fe4f8ba.webp)  
Figure 4 | Precipitation results. (a) CRPS of precipitation forecasts evaluated against IMERG (6h accumulation), MRMS (6h) and rain gauges (24h). Computed for 00/12 UTC initializations. (b) Brier score scorecard for the WN3 PARDIG head with respect to WN2 for different thresholds evaluated against IMERG, MRMS and rain gauges for 6h accumulation. Computed for 00/06/12/18 UTC initializations. (c) Latency-adjusted CRPS comparing hourly with 6-hourly initializations evaluated against IMERG for 1h accumulations. x-axis shows operational lead time (see Section 3.3). (d) Reliability diagrams of the WN3 PARDIG head, WN2 and ENS for 1mm / 6h accumulation evaluated against IMERG. Reliability diagrams computed for 00/12 UTC initializations.

### 4.3 Precipitation evaluation

WN3's PARDIG head predictions greatly improve precipitation skill when evaluated against a range of ground truths. Evaluations against global probabilistic baselines WN2 and ENS show a reduction in CRPS by up to $60\%$ for IMERG, $30\%$ for MRMS and $10\%$ for rain gauge measurements for early lead times (Figure 4a). The IMERG head naturally shows lower errors when using IMERG as a ground truth, but performs worse against MRMS, and similarly against 24h rain gauge measurements. More fine-grained analysis using the Brier Score for different precipitation rates in Figure 4b shows that improvements are most pronounced for low precipitation rates around the rain/no-rain threshold; Figure A.6 shows comparisons that include ENS and both WN3 precipitation heads. For higher rates absolute Brier Score values become very small and less reliable at longer lead times, highlighting the

![](images/975c6b26b80201676efdf047e194a5d65d5e21f0ab66a95e2760765a7e93fcd7.webp)  
Tropical cyclone evaluation

![](images/57c15e6de71a23d52f8f7e7eab84e921f7dc8c41e9b84d444bbb973efa1e7d88.webp)

![](images/7264243008a01d7bf7f92d0affe4d13b4ffc5f3fe0a4a69e94210f1f846b58bb.webp)  
Figure 5 | Cyclone results. Ensemble mean track, intensity and extent error for WN2 and WN3. Intensity is defined as the maximum 1-minute sustained wind speed. Extent error is the mean absolute error of 34kt wind radii forecasts averaged over all quadrants. Evaluations for 00/06/12/18 UTC initializations in 2024. Forecasts are homogenized across WN2 and WN3, and include cyclones across all basins across the globe. We also restrict to data points classified as tropical or subtropical in nature in IBTrACS (Knapp et al., 2010; Gahtan et al., 2024), excluding extratropical or unclassified systems.

need for more specific precipitation metrics.

For precipitation forecasts, it is especially important that forecasts are well calibrated, meaning that predicted probabilities of rain, on average, match the actual occurrence frequency. Reliability diagrams for the WN3 PARDIG head, as well as WN2 and ENS, show that WN3 is better calibrated against IMERG compared to previous global models, which are overconfident in their predictions (Figure 4d). Notably, calibration also remains stable throughout the 15 day forecast. The pronounced underdispersion of ENS at 6 hours lead time is likely a symptom of model spin-up.

Finally, we focus on the impact of hourly initializations enabled by using low-latency geostationary satellite observations (Figure 4c and Figure A.7). For this we compare the latency adjusted skill of the 6-hourly WN3 PARDIG head predictions to the hourly updates. The hourly forecasts show improved skill, particularly for early lead times. The lead time gained is 2–3 hours, which is in line with expectations since the average latency advantage of hourly over 6-hourly initializations is roughly 3 hours. This gain is important for quickly developing storms.

### 4.4 Tropical cyclone evaluation

We follow the evaluation protocol of Alet et al. (2026) and compare WN3 against WN2 in a global homogeneous evaluation. WN2 is a modified version of WeatherNext Cyclones (WN-C) from Alet et al. (2026) with the same training protocol and nearly identical training data, except it also uses 100-metre wind as inputs and targets. Apart from this difference, the performance of WN2 and WN-C are extremely similar on both atmospheric and cyclone variables, and were the state-of-the-art in AI-based cyclone forecasting in the 2025 season. Figure 5 shows relatively small, but consistent improvements in mean absolute error of both the ensemble mean track and intensity forecasts. Extent improvements are more sizeable between 1- and 3-day lead times. At the same time, we also observed that WN3 tended to be generally more under-spread than WN2 on both intensity and extent (Figures A.8 and A.9). This under-spreading may be due to the larger size of the model which could induce some amount of overfitting on the cyclone variables.

![](images/d3264ba21619f6e859a04b640ef8111631393afd06e5444948ab593da9a7692a.webp)

(a) Real-time CRPS scorecard vs AIFS ENS v2: Upper-level variables @0.25°  
(b) Real-time CRPS scorecard vs AIFS ENS v2: Single-level variables @0.1°  
![](images/6e5505986f999ec88a59e41633201557fc6ff5604dd228a92a363a22e0827db7.webp)

(c) Real-time CRPS against held-out METAR stations  
![](images/5ef2fac3e82473324a3e86ec2a97008aa84260ed0b54fb9e094ea455d5353477.webp)

![](images/9da3d337878480cca839c5c8d75504f743e938e6738da5673ad86f99aad28a15.webp)

![](images/9c1083ea3110a63ec33de23f57631eb690e6f2afed406b004566e251f70a4601.webp)  
(d) Real-time CRPS against precipitation ground truths

![](images/ac27c48b8594e680a324330ff5a57199f5630c46ef499b66af79bcd4c5e443bd.webp)

![](images/a093fa78dec9aa8af1ee541ba6cbd98de5aee685de8e26bab55bb49b6a69c5e1.webp)

![](images/3bf5e00baf0002b700efff69d78d46b0beb827bc0a5775dad60bd05e44f38a62.webp)  
Figure 6 | Real-time evaluation (a) Upper level CRPS scorecard with respect to AIFS ENS v2 at 0.25°. Ground truth for AIFS ENS is the AIFS ENS Control fc0, while the ground truth for WN3 is HRES-fc0; (b) Single-level evaluations at 0.1°. 0.25° AIFS forecasts are bilinearly interpolated. (c) Evaluations against METAR surface stations not seen during WN3 training. 0.25° and 0.1° 2m temperature forecasts are lapse-rate adjusted. (d) Precipitation evaluations against MRMS (6h accumulation) and rain gauges (6 and 24h). For visual clarity, 6h lines in (c) and (d) have been smoothed with a 24 hour running average. All evaluations are for July 1 to August 11 on 00/12 UTC initializations.

### 4.5 Real-time evaluation

To fairly compare the actual operational skill of the leading AI weather models, we run a quasi-real time evaluation using the operational data feeds of WN3, WN2 and AIFS ENS for the 6-week period July 1 to Aug 11 2026. This time period was chosen to allow us to evaluate our production model, which was trained until June 30 2026 in order to include 50r1 data. While 6 weeks make for a relatively small sample size, clear trends are still visible but it is important to not over-interpret smaller signals. WN2's operational checkpoint was trained until the end of 2024, and thus does not include 50r1, while both WN3 and AIFS ENS v2 include some of it in their training data.

WN3 outperforms AIFS ENS across all upper level variables with an average improvement of roughly 10% in the first forecast week (Figure 6a). For single-level variables, we evaluate against $0.1^{\circ}$ HRES-fc0 ground truth, interpolating the $0.25^{\circ}$ AIFS ENS forecasts. There, WN3 has a substantial advantage. Part of this is due to differences in interpolation and the choice of ground truth (see Section A.3 and Figure A.10). Even when accounting for these differences, however, WN3 outperforms AIFS ENS on the majority of variables and lead times. On station evaluations the WN3 station head shows a substantial reduction in 2m temperature and relative humidity error with respect to AIFS ENS (Figure 6c). The WN3 $0.1^{\circ}$ analysis predictions also perform strongly when evaluated against stations with a 5% improvement in wind speed CRPS over the baselines. AIFS ENS is roughly on par with WN2 for this period on 2m temperature and slightly worse on 10m wind speed.

For precipitation, we evaluate against MRMS (6h) and rain gauges (6 and 24h). IMERG Final was not available for this real-time period. Because of the limited sample size, the precipitation evaluations are relatively noisy, especially for MRMS which only has limited geographic coverage. For MRMS, the PARDIG head has the lowest CRPS compared to the IMERG head and other baselines by some margin. For the rain gauge evaluations the PARDIG and IMERG heads are roughly on par, with a substantial gap to AIFS ENS, which itself performs strongly against WN2 and ENS.

### 4.6 Joint forecast skill and artifacts

Despite being trained to optimize marginal skill, FGN is able to produce largely realistic joint structures (Alet et al., 2025). This is evident in its ability to produce reliable forecasts of cyclones (Alet et al., 2026), derived (wind speed and relative humidity) and accumulated variables (6 or 24h precipitation) as well as realistic-looking forecast visuals (Figure A.11). Further, spatial metrics show strong performance across spatial scales (see Fig. 3 in Alet et al., 2025). Here, we perform a spatially pooled evaluation of the WN3 PARDIG head precipitation forecasts (Figure 7a) for 6h accumulations. No systematic degradation of forecast skill is evident for larger pooling sizes. This is important for making reliable probabilistic predictions of cumulative precipitation over larger areas, used for example in flood forecasting.

Nevertheless, spatial and temporal artifacts are visible in individual WN3 samples. These issues arise because optimizing for marginal CRPS allows the model to 'cheat' on the covariance structure to maximize point-wise skill. One manifestation of this behaviour, first noted in WN2 (Fig. 5 of Alet et al., 2025), is the appearance of distinct hexagonal patterns that reflect the model's underlying grid mesh structure. While visible to some degree across most variables, they are most severe in precipitation and station outputs. Figure 7b illustrates these patterns in the PARDIG head, where we have chosen a colormap with a deliberately low maximum hourly accumulation of $1\mathrm{mm}$ in order to show the artifacts clearly (see Figure A.13 for station head examples). These artifacts are still visible in the ensemble mean, but less so in the ensemble median. We find that the PARDIG head has more pronounced artifacts than the IMERG head and believe this is due to PARDIG having a sharper distribution, leading to higher overall skill for the PARDIG head but making individual member artifacts more evident (Figure A.12).

Further, temporal discontinuities across the 6h outer time step boundaries are evident in the station output head, and to some degree the PARDIG and IMERG output heads. (Note that this does not apply to the hourly analysis output, which has no noticeable discontinuities.) The station output head also exhibits a per-ensemble-member global bias, where one sample will tend to be warmer or colder globally compared to the ensemble mean. This global bias changes with each 6 hour time step as a new noise vector is drawn. Figure 7c shows the hourly temporal difference in 2m temperature station head predictions $\Delta T_{2m}$, which clearly shows the large jumps across 6h boundaries (12h to 13h). However, marginal statistics, such as quantiles, are largely artifact-free (except in Antarctica which is badly constrained in the station head due to the lack of observation data). Since many downstream applications rely primarily on ensemble statistics like median or threshold-exceedance probabilities, these forecasts remain highly usable.

![](images/9c785ef1385bcb4b7aa589a99f6280c6739f818832ec3bccea5e3784f03275cc.webp)

(a) Pooled CRPS vs ENS @0.1°: IMERG (6h)  
![](images/e5a100999da587477c29628c015971612b7f721b80795f6956874a3f5f7f94c7.webp)  
(b) PARDIG head visualization

(c) Hourly temperature increments ( $\Delta T_{2m}$ )  
![](images/218acebface1261cc41e10a599a7a41226dc0ac21b0e12bce05636836ab7e37a.webp)  
Figure 7 | Pooled metrics and artifact visualization. (a) 6h precipitation accumulation CRPS scorecard of WN3 PARDIG head with respect to ENS evaluated against IMERG at different pooling sizes for average and max pooling. (b) Example of artifacts in 24h PARDIG head forecasts (1h accumulation) for a single member, the 64-member ensemble mean and median for 24h forecast lead time (note that the color bar saturates at 1mm for the purposes of visualization). (c) Visualization of hourly temporal differences in the WN3 station head for 2m temperature. 12 to 13h exemplifies the transition between outer 6h time steps; (top two rows) 2 individual ensemble members; (bottom three rows) Temporal differences in ensemble quantiles ( $q = 0.5$ and 0.9). All examples for 2026-07-01T00.

## 5 Discussion

WeatherNext 3 offers substantial improvements over previous operational global weather models in forecast skill and capabilities. In terms of raw medium-range forecast skill, it sets a new state-of-the-art for probabilistic weather prediction, outperforming both its predecessor WN2 and ECMWF's AIFS ENS v2 on a vast majority of analysis metrics. WN3 also produces output of single-level variables at 0.1°, matching the resolution of the best traditional global NWP system, ECMWF ENS. In addition, leveraging low-latency satellite input allows WN3 to be initialized every hour, rather than every 6 hours as is typical for most global weather models, allowing the model to adapt to rapidly changing weather phenomena, which delivers a boost in precipitation skill in early lead times.

Another jump in performance comes from directly training against high-quality observation data, circumventing known biases and inaccuracies in analysis data. For precipitation, we use our own precipitation reanalysis, PARDIG, derived from global space-borne radar data. This results in improved and more reliable precipitation forecasts, evaluated against a range of ground truths. For on-the-ground temperature and humidity, weather stations serve as the gold standard observations. Traditionally, sparse data sources have been hard to use in machine learning models. WN3's architecture allows us to train directly against sparse data, yet still produce predictions anywhere on the globe provided easily available metadata, such as elevation and a land/sea mask. These predictions show a substantial reduction in error, even when evaluated against unseen locations. It is important to highlight that machine learning-based post-processing approaches for correcting global model output to station observations have been an established part of the weather forecasting toolkit for many decades (Glahn and Lowry, 1972; Gneiting et al., 2005; Hewson and Pillosu, 2021). By directly incorporating station calibration into the model, WN3 has the advantage of not needing a separate calibration stage. This reduces processing time and allows the station head to directly tap into the core model latent. Another feature of WN3's station head is its strong spatial generalization. Post-processing methods that generalize beyond the training stations are an active area of research but, again, require training, fine-tuning and running a separate model (Vannitsem et al., 2021).

We believe that WN3 represents a major step forward for AI-based weather predictions by going beyond relying purely on analysis and utilizing information-dense, low-latency observation data. Physics-based analyses provide an uninterrupted, dense dataset perfect for training AI models. The existence of ERA5, for instance, has been a major contributor to the rapid advancement of AI weather models. However, it has also long been acknowledged that analysis only represents a best guess of the atmosphere, unable to use all observation sources to their full extent and exhibiting biases, especially for small scale processes. Here we demonstrate that augmenting an analysis-based model with observations in input and output allows us to alleviate these shortcomings and combine the best of both worlds.

## Acknowledgments

In alphabetical order, we thank Abby Bullock, Alex Wilkins, Aliyah Bond, Avinatan Hassidim, Bradley Goldstein, Christian Wagner, Daniel Rothenberg, Daniel Worrall, Darshan Prajapati, David Landry, Devaja Shah, Drew Bollinger, Drew Purves, Elinor Kruse, Emily Morris, Emma Yousif, Gaby Pearl, Hans Mohrmann, Jash Rana, Jenny Shepard, Jessica Sapick, Juanita Bawagan, Julian Green, Kasia Mohammed, Kunal Shah, Leen Verburgh, Marc Deisenroth, Marcus Trail, Natalie Williams, Piyush Ingale, Rachel Stigler, Rahul Mahrsee, Raia Hadsell, Reuven Sayag, Ryan Keisler, Shail Parekh, Shubham Joshi, Shubham Kumar, Stephanie Sanchez, Thomas Turnbull, Zach Hynes, and Zoubin Ghahramani.

We also thank ECMWF and NOAA for providing invaluable datasets to the research community, and the experts at NHC, UKMet and WNI.

## Disclaimer

Experimental Forecasts: WeatherNext is an automated, experimental AI system under active research. Predictions are provided "as-is" for informational purposes and are not official severe weather warnings. For protection of life and property, always defer to official alerts from your local emergency authorities and national meteorological services. Use of WeatherNext and its output are subject to our Terms of Service.

This document is based on data and products of the European Centre for Medium-Range Weather Forecasts (ECMWF).

## References

S. Agrawal, M. A. Hassen, E. A. Brempong, B. Babenko, F. Zyda, O. Graham, D. Li, S. Merchant, S. H. Potes, T. Russell, et al. An operational deep learning system for satellite-based high-resolution global nowcasting. arXiv preprint arXiv:2510.13050, 2025.

F. Alet, A. K. Jeewajee, M. B. Villalonga, A. Rodriguez, T. Lozano-Perez, and L. Kaelbling. Graph element networks: adaptive, structured computation and memory. In international conference on machine learning, pages 212–222. PMLR, 2019.

F. Alet, I. Price, A. El-Kadi, D. Masters, S. Markou, T. R. Andersson, J. Stott, R. Lam, M. Willson, A. Sanchez-Gonzalez, et al. Skillful joint probabilistic weather forecasting from marginals. arXiv preprint arXiv:2506.10772, 2025.

F. Alet, T. R. Andersson, I. Price, S. Markou, A. El-Kadi, D. Masters, A. Li, S. Merchant, N. Williams, G. Thornton, et al. Operational tropical cyclone forecasting with ai. Nature, pages 1–3, 2026.

M. Andrychowicz, L. Espeholt, D. Li, S. Merchant, A. Merose, F. Zyda, S. Agrawal, and N. Kalchbrenner. Deep learning for day forecasts from sparse observations. arXiv preprint arXiv:2306.06079, 2023.

P. Bauer, A. Thorpe, and G. Brunet. The quiet revolution of numerical weather prediction. Nature, 525(7567):47–55, 2015.

K. Bi, L. Xie, H. Zhang, X. Chen, X. Gu, and Q. Tian. Accurate medium-range global weather forecasting with 3d neural networks. Nature, 619(7970):533–538, 2023.

P. Bougeault, Z. Toth, C. Bishop, B. Brown, D. Burridge, D. H. Chen, B. Ebert, M. Fuentes, T. M. Hamill, K. Mylne, et al. The thorpex interactive grand global ensemble. Bulletin of the American Meteorological Society, 91(8):1059–1072, 2010.

S. R. Cachay, D. Watson-Parris, and R. Yu. U-cast: A surprisingly simple and efficient frontier probabilistic ai weather forecaster. arXiv preprint arXiv:2604.09041, 2026.

J. P. Cangialosi and J. Martinez. National hurricane center forecast verification report: 2025 hurricane season. Technical report, National Hurricane Center (NHC), 2026. URL https://www.nhc.noaa.gov/verification/pdfs/Verification\_2025.pdf.

J. J. Danielson and D. B. Gesch. Global multi-resolution terrain elevation data 2010 (GMTED2010). Technical Report 2011-1073, U.S. Geological Survey, 2011. URL https://doi.org/10.3133/ofr20111073.

C. Diaconu, J. Scholz, A. Shysheya, S. Markou, P. Mukhopadhyay, M. Cranmer, and R. E. Turner. Otter weather: Skillful and computationally efficient medium-range weather forecasting. arXiv preprint arXiv:2606.26421, 2026.

ECMWF. ECMWF High Resolution (HRES) Analysis Dataset, 2023. URL https://www.ecmwf.int. Available under Creative Commons Attribution 4.0 International (CC BY 4.0).

ECMWF. Implementation of AIFS v2. ECMWF Newsletter, 187:16–22, 2026a. URL https://www.ecmwf.int/en/newsletter/187/news/implementation-aifs-v2.

ECMWF. Dissemination Schedule. https://confluence.ecmwf.int/spaces/DAC/pages/272310483/Dissemination+schedule, 2026b. Accessed: 2026-09-02.

C. A. Ferro, D. S. Richardson, and A. P. Weigel. On the effect of ensemble size on the discrete and continuous ranked probability scores. Meteorological Applications: A journal of forecasting, practical applications, training techniques and modelling, 15(1):19–24, 2008.

E. Freeman, S. D. Woodruff, S. J. Worley, S. J. Lubker, E. C. Kent, W. E. Angel, D. I. Berry, P. Flick, R. Freeman, P. G. Hutchins, R. Kolper, R. W. Reynolds, and S. R. Smith. ICOADS Release 3.0: A major update to the historical marine climate record. International Journal of Climatology, 37(5):2211–2232, 2017. doi: 10.1002/joc.4775.

J. Gahtan, K. R. Knapp, C. J. Schreck, H. J. Diamond, J. P. Kossin, and M. C. Kruk. International best track archive for climate stewardship (ibtracs) project, version 4r01. NOAA National Centers for Environmental Information. doi:10.25921/82ty-9e16, 2024.

Y. Gal and Z. Ghahramani. Dropout as a bayesian approximation: Representing model uncertainty in deep learning. In international conference on machine learning, pages 1050–1059. PMLR, 2016.

H. R. Glahn and D. A. Lowry. The use of model output statistics (mos) in objective weather forecasting. Journal of Applied Meteorology and Climatology, 11(8):1203–1211, 1972.

W. B. Glenn et al. Verification of forecasts expressed in terms of probability. Monthly weather review, 78(1):1–3, 1950.

T. Gneiting, A. E. Raftery, A. H. Westveld III, and T. Goldman. Calibrated probabilistic forecasting using ensemble model output statistics and minimum crps estimation. Monthly weather review, 133(5):1098–1118, 2005.

M. Grecu, W. S. Olson, S. J. Munchak, S. Ringerud, L. Liao, Z. Haddad, B. L. Kelley, and S. F. McLaughlin. The gpm combined algorithm. Journal of Atmospheric and Oceanic Technology, 33(10):2225–2245, 2016. doi: 10.1175/JTECH-D-16-0019.1.

A. Gupta, A. Subramaniam, M. S. Pritchard, K. Kashinath, S. Frolov, K. Lieberman, C. Miller, N. Silverman, and N. D. Brenowitz. Healda: Highlighting the importance of initial errors in end-to-end ai weather forecasts. arXiv preprint arXiv:2601.17636, 2026.

T. Haiden, M. Janousek, F. Vitart, F. Prates, M. Maier-Gerber, C. W. Y. Li, and M. Chevallier. Evaluation of ecmwf forecasts, 09/2025 2025.

H. Hersbach, B. Bell, P. Berrisford, S. Hirahara, A. Horányi, J. Muñoz-Sabater, J. Nicolas, C. Peubey, R. Radu, D. Schepers, A. Simmons, C. Soci, S. Abdalla, X. Abellan, G. Balsamo, P. Bechtold, G. Biavati, J. Bidlot, M. Bonavita, G. De Chiara, P. Dahlgren, D. Dee, M. Diamantakis, R. Dragani, J. Flemming, R. Forbes, M. Fuentes, A. Geer, L. Haimberger, S. Healy, R. J. Hogan, E. Hólm, M. Janisková, S. Keeley, P. Laloyaux, P. Lopez, C. Lupu, G. Radnoti, P. de Rosnay, I. Rozum, F. Vamborg, S. Villaume, and J.-N. Thépaut. The ERA5 global reanalysis. Quarterly Journal of the Royal Meteorological Society, 146(730):1999–2049, 2020. doi: 10.1002/qj.3803.

T. D. Hewson and F. M. Pillosu. A low-cost post-processing technique improves weather forecasts around the world. Communications Earth & Environment, 2(1):132, 2021.

G. J. Huffman, D. T. Bolvin, D. Braithwaite, K. Hsu, R. Joyce, C. Kidd, E. Nelkin, and P. Xie. Nasa global precipitation measurement (gpm) integrated multi-satellite retrievals for gpm (imerg) version 07. Algorithm theoretical basis document (ATBD) version, 47, 2023.

B. Ingleby. Global assimilation of air temperature, humidity, wind and pressure from surface stations. Quarterly Journal of the Royal Meteorological Society, 141(687):504–517, 2015.

M. S. Ingstad, M. C. Clare, O. Ersland, V. Gahlen, H. H. Haugen, O. Miralles, E. M. Nordhagen, T. N. Nipen, I. A. Seierstad, J. B. Bremnes, et al. Hourglass: A probabilistic data-driven temporal downscaler for global and regional weather forecasting. arXiv preprint arXiv:2607.11457, 2026.

K. R. Knapp, M. C. Kruk, D. H. Levinson, H. J. Diamond, and C. J. Neumann. The International Best Track Archive for Climate Stewardship (IBTrACS): Unifying tropical cyclone data. Bulletin of the American Meteorological Society, 91(3):363–376, 2010. doi: 10.1175/2009BAMS2755.1.

D. Kochkov, J. Yuval, I. Langmore, P. Norgaard, J. Smith, G. Mooers, M. Klöwer, J. Lottes, S. Rasp, P. Düben, et al. Neural general circulation models for weather and climate. Nature, 632(8027):1060–1066, 2024.

J. Kossaifi, N. Kovachki, M. Mardani, D. Leibovici, S. Ravuri, I. Shokar, E. Calvello, M. S. Abbas, P. Harrington, A. Subramaniam, et al. Demystifying data-driven probabilistic medium-range weather forecasting. arXiv preprint arXiv:2601.18111, 2026.

R. Lam, A. Sanchez-Gonzalez, M. Willson, P. Wirnsberger, M. Fortunato, F. Alet, S. Ravuri, T. Ewalds, Z. Eaton-Rosen, W. Hu, et al. Learning skillful medium-range global weather forecasting. Science, 382(6677):1416–1421, 2023.

S. Lang, M. Leutbecher, and P. Maciel. A multi-scale loss formulation for learning a probabilistic model with proper score optimisation. arXiv preprint arXiv:2506.10868, 2025.

S. Lang, M. Alexe, M. C. Clare, C. Roberts, R. Adewoyin, Z. Ben Bouallègue, M. Chantry, J. Dramsch, P. D. Dueben, S. Hahner, et al. Aifs-crps: ensemble forecasting using a model trained with a loss function based on the continuous ranked probability score. npj Artificial Intelligence, 2(1):18, 2026.

D. A. Lavers, A. Simmons, F. Vamborg, and M. J. Rodwell. An evaluation of era5 precipitation for climate monitoring. Quarterly Journal of the Royal Meteorological Society, 148(748):3152–3165, 2022.

K. Lean and N. Bormann. Using model cloud information to reassign low-level atmospheric motion vectors in the ecmwf assimilation system. Journal of Applied Meteorology and Climatology, 62(3):361–376, 2023.

R. Liu, X. Zhang, W. Wang, Y. Wang, H. Liu, M. Ma, and G. Tang. Global-scale era5 product precipitation and temperature evaluation. Ecological Indicators, 166:112481, 2024.

S. Moazami and M. Najafi. A comprehensive evaluation of gpm-imerg v06 and mrms with hourly ground-based precipitation observations across canada. Journal of Hydrology, 594:125929, 2021.

A. H. Murphy and R. L. Winkler. Reliability of subjective probability forecasts of precipitation and temperature. Journal of the Royal Statistical Society Series C: Applied Statistics, 26(1):41–47, 1977.

NCEP. NCEP, cited 2011: Format of the tropical cyclone vital statistics records, 2025. URL http://www.emc.ncep.noaa.gov/mmb/data\_processing/tcvitals\_description.htm.

Z. Ni, J. Weyn, H. Zhang, Y. Xiang, J. Bian, W. Jin, K. Thambiratnam, Q. Zhang, H. Dong, and H. Sun. Huracan: A skillful end-to-end data-driven system for ensemble data assimilation and weather prediction. arXiv preprint arXiv:2508.18486, 2025.

NOAA National Severe Storms Laboratory and NCEP. Multi-Radar Multi-Sensor (MRMS) System Quantitative Precipitation Estimation (QPE). NOAA NSSL and NCEP, 2024. URL https://www.nssl.noaa.gov/projects/mrms/.

E. Pinnington, P. Lean, M. Alexe, E. Boucher, S. Lang, P. Laloyaux, G. Mertes, T. Kral, P. de Rosnay, M. Chantry, et al. Aifs-dop: End-to-end medium-range weather prediction from observations alone with machine learning. arXiv preprint arXiv:2606.19093, 2026.

I. Price, A. Sanchez-Gonzalez, F. Alet, T. R. Andersson, A. El-Kadi, D. Masters, T. Ewalds, J. Stott, S. Mohamed, P. Battaglia, et al. Probabilistic weather forecasting with machine learning. Nature, 637(8044):84–90, 2025.

S. Rasp, S. Hoyer, A. Merose, I. Langmore, P. Battaglia, T. Russell, A. Sanchez-Gonzalez, V. Yang, R. Carver, S. Agrawal, et al. Weatherbench 2: A benchmark for the next generation of data-driven global weather models. Journal of Advances in Modeling Earth Systems, 16(6):e2023MS004019, 2024.

S. Ravuri, K. Lenc, M. Willson, D. Kangin, R. Lam, P. Mirowski, M. Fitzsimons, M. Athanassiadou, S. Kashem, S. Madge, et al. Skilful precipitation nowcasting using deep generative models of radar. Nature, 597(7878):672–677, 2021.

Research Data Archive at NCAR and NOAA NCEI. International Comprehensive Ocean-Atmosphere Data Set (ICOADS) Release 3, Individual Observations. NSF National Center for Atmospheric Research and NOAA, 2016.

T. M. Smith, V. Lakshmanan, G. J. Stumpf, K. L. Ortega, K. Hondl, K. Cooper, K. M. Calhoun, D. M. Kingfield, K. L. Manross, R. Toomey, et al. Multi-radar multi-sensor (mrms) severe weather and aviation products: Initial operating capabilities. Bulletin of the American Meteorological Society, 97(9):1617–1630, 2016.

C. Soci, H. Hersbach, A. Simmons, P. Poli, B. Bell, P. Berrisford, A. Horányi, J. Muñoz-Sabater, J. Nicolas, R. Radu, et al. The era5 global reanalysis from 1940 to 2022. Quarterly Journal of the Royal Meteorological Society, 150(764):4014–4048, 2024.

C. K. Sønderby, L. Espeholt, J. Heek, M. Dehghani, A. Oliver, T. Salimans, S. Agrawal, J. Hickey, and N. Kalchbrenner. Metnet: A neural weather model for precipitation forecasting. arXiv preprint arXiv:2003.12140, 2020.

S. Vannitsem, J. B. Bremnes, J. Demaeyer, G. R. Evans, J. Flowerdew, S. Hemri, S. Lerch, N. Roberts, S. Theis, A. Atencia, et al. Statistical postprocessing for weather forecasts: Review, challenges, and avenues in a big data world. Bulletin of the American Meteorological Society, 102(3):E681–E699, 2021.

A. Vaughan, S. Markou, W. Tebbutt, J. Requeima, W. P. Bruinsma, T. R. Andersson, M. Herzog, N. D. Lane, M. Chantry, J. S. Hosking, et al. Aardvark weather: end-to-end data-driven weather forecasting. arXiv preprint arXiv:2404.00411, 2024.

WindBorne Systems. What's new in weathermesh-6, June 2026. URL https://windbornesystems.com/blog/introducing-wm-6.

D. Zanaga, R. Van De Kerchove, D. Daems, W. De Keersmaecker, C. Brockmann, G. Kirches, J. Wevers, O. Cartus, M. Santoro, S. Fritz, M. Lesiv, M. Herold, N.-E. Tsendbazar, P. Xu, F. Ramoino, and O. Arino. ESA WorldCover 10 m 2021 v200, 2022. URL https://doi.org/10.5281/zenodo.7254221.

P. Zhao, J. Bian, Z. Ni, W. Jin, J. Weyn, Z. Fang, S. Xiang, H. Dong, B. Zhang, H. Sun, et al. Omg-hd: A high-resolution ai weather model for end-to-end forecasts from observations. arXiv preprint arXiv:2412.18239, 2024.

P. Zhao, S. Xiang, W. Jin, Z. Ni, J. Bian, Z. Fang, H. Sun, B. Zhang, R. E. Turner, J. Weyn, et al. Skillful high-resolution weather forecasting independent of physical models. arXiv preprint arXiv:2605.28153, 2026.

## Appendix

### A.1 Model details

#### A.1.1 Model formulation

To restate our notation from Section 2, the atmosphere at timestep t and spatial location s is represented by a set of N spatio-temporal fields (indexed by i),

$$
\mathbf {W} _ {t} = \left\{f _ {i} (s, t): \mathcal {S} _ {i} \times \mathcal {T} _ {i} \to \mathcal {V} _ {i} \right\} _ {i = 1} ^ {N},\tag{A.1}
$$

where each field $f_{i}$ denotes a physical variable over spatial domain $S_{i} \subseteq S^{2}$, continuous or discrete time subset $T_{i} \subseteq R$, and value space $V_{i}$.

We parameterise the single-step conditional with a learnable operator $\Phi_{\theta}$:

$$
\mathbf {W} _ {\left((t) \Delta , (t + 1) \Delta \right]} = \Phi_ {\theta} \left(\mathbf {W} _ {\left((t - 2) \Delta , t \Delta \right]}, \boldsymbol {\xi} _ {t}\right),\tag{A.2}
$$

where $\xi_{t}$ is a single noise vector that parameterises aleatoric forecast uncertainty via conditional normalisation layers, and $(t)\Delta$ indexes the t-th $\Delta$ -wide time interval.

WN3 builds on FGN (Alet et al., 2025), which underpins WeatherNext 2.

Latent grids and processor mesh. The operator $\Phi_{\theta}$ follows an encode-process-decode structure. There are two input grids, one input at each resolution, indexed by $j \in \{0,1\}$. Denote each input as $\mathcal{E}_{j,t} \in \mathbb{R}^{a_j \times b_j \times c_j}$ with spatial resolution ( $a_j \times b_j$ ) and $c_j$ channels. $\mathcal{E}_{j,t}$ is first encoded point-wise to a latent grid $X_{j,t} \in \mathbb{R}^{a_j \times b_j \times 1024}$, and then encoded by a Graph Neural Network (GNN) into a 6-times-refined icosahedral mesh latent $Z_{j,t} \in \mathbb{R}^{40962 \times 1024}$, an operation which also produces an updated grid latent $X_{j,t}^{\text{skip}} \in \mathbb{R}^{a_j \times b_j \times 1024}$. A unified latent mesh $\mathbf{Z}_t = \sum_j Z_{j,t}$ is then processed by an $L$ -layer graph transformer, before being decoded back to the latent grid and added to $X_{j,t}^{\text{skip}}$ yielding $\bar{X}_{j,t}$.

Gridded and continuous output heads. Gridded fields are decoded onto fixed latitude-longitude grids at their native resolutions $(a_{j} \times b_{j})$, pointwise, from $\bar{X}_{j,t}$ via a Multilayer Perceptron (MLP). Surface station predictions are decoded as a continuous query from a $0.1^{\circ}$ latent grid (i.e. $a_{j} = 1801, b_{j} = 3600$ ): for any point $(s, \delta t) \in S^{2} \times [0, \Delta]$, the prediction is

$$
\mathbf {v} (s, \delta t) = \operatorname{MLP} _ {\text { stn }} \left(\operatorname{Interp} \left(\psi ([ X _ {j, t} ^ {\text { skip }} \| \bar {X} _ {j, t} ]), s\right) \| \mathbf {m} (s, \delta t)\right),\tag{A.3}
$$

where $\mathrm{Interp}(\cdot, s)$ bilinearly interpolates a grid latent to $s$ after the latent is processed by a 4-layer, width-768 convolutional neural network (CNN) $\psi$. The input to this CNN is the concatenation of the input and decoded latents $[X_{j,t}^{\mathrm{skip}} \parallel \bar{X}_{j,t}]$, $\mathbf{m}(s, \delta t) = \mathrm{MLP}_{\mathrm{mdata}}([\mathrm{elevation}(s), \mathrm{is\_land}(s), \delta t]) \in \mathbb{R}^{768}$ encodes local surface features alongside the normalized relative observation query time $\delta t \in [-1, 0]$ with a 1-hidden layer width-768 MLP, $\mathrm{MLP}_{\mathrm{stn}}$ is a 2-hidden-layer width-768 MLP, and $\parallel$ indicates concatenation along the feature axis. This follows the continuous querying approach of Alet et al. (2019) from a common processor mesh, enabling training on sparse, irregularly located observations and inference at arbitrary spatial and temporal query points.

Training objective. The model is trained end-to-end on a composite loss accumulated over R autoregressive rollout steps. We use the fair Continuous Ranked Probability Score (CRPS) with two sampled trajectories $f(\cdot, \xi_{1:t}^{1}), f(\cdot, \xi_{1:t}^{2}) =: f^{1,2}$ and corresponding target $\hat{f}$. For field i, the loss $\ell_{i}(\cdot, \cdot)$ averages over that field's own set of spatial positions $S_{i} \subset S^{2}$ and temporal samples $T_{i}$, so that the per-modality weights $\lambda_{i}$ (see Table A.3) control relative importance independently of grid size or sampling density:

$$
\mathcal {L} = \sum_ {i = 1} ^ {N} \lambda_ {i} \underset {(s, q) \in \mathcal {S} _ {i} \times \mathcal {T} _ {i}} {\text { avg }} \ell_ {i} \left(\hat {f} _ {i} (s, q), f _ {i} ^ {1, 2} (s, q)\right).\tag{A.4}
$$

For stations, the average runs over the variable-sized set of available reports within each $\Delta$ -wide window. For gridded cyclone output fields, the average runs over all grid points for which the gridded target is not NaN (see Alet et al. (2026)). This design ensures that sparse modalities (stations, cyclones) are not overwhelmed by the much larger gridded fields.

Within the atmospheric analysis fields, each variable-pressure-level pair $(\nu, p)$ carries its own weight $\lambda_{\nu, p}$:

$$
\mathcal {L} _ {t} ^ {\mathrm{atm}} = \sum_ {\nu = 1} ^ {C} \sum_ {p = 1} ^ {P} \lambda_ {\nu , p} \underset {(s, h) \in \mathcal {S} _ {\nu} \times \mathcal {T} _ {\nu}} {\text {avg}} \operatorname{CRPS} \left(\hat {f} _ {\nu , p} (s, h), f _ {\nu , p} ^ {1, 2} (s, h)\right).\tag{A.5}
$$

where pressure level weighting is as in Alet et al. (2026) and relative variable weightings are specified in Table A.3. For all variables specified as input and output in Table 1, with the exception of geostationary satellite fields, the target above is the residual with respect to the last input frame. Similarly, analysis variables defined on subtime channels target the residual with respect to the corresponding non-subtime variable on the outer frames. This includes the pressure-level slices, for which the corresponding level from the outer frame is used.

#### A.1.2 Additional model modifications

Apart from the key features mentioned in the main text, we add the following model changes:

Global mean loss. For precipitation and cloud cover variables we observed that models trained solely on local (point-wise) marginal CRPS exhibited substantial per-sample bias across individual ensemble members. To mitigate this, we incorporated a globally pooled CRPS component into the training loss, weighted at a factor of 0.3 to the corresponding base variable's loss weight. We found this to be a simple-but-effective fix, related to spherical harmonic losses (Kochkov et al., 2024) or Gaussian smoothing (Lang et al., 2025). While this pooled objective effectively eliminates per-sample bias for some variables, we found that applying it to sparse station variables exacerbated mesh-scale artifacts; we therefore omitted the pooled loss for station targets.

Cumulative variables. WN3 uses HRES-fc0-5 as both an input and a training target. We model cumulative variables ( $cdir, fdir, ssrd$ and $tp$ ) as the accumulation within a given time period (e.g. for an initialization time of 03 UTC and a lead time of 1 hour it would be the accumulation from 03 UTC to 04 UTC). In HRES these variables are defined as accumulations from time 0, so we "de-accumulate" them. However, for HRES-fc0 this leaves us with a constant value of 0. In this case, during training, we populate these variables using the HRES-fc6 values from the prior initialization time as necessary. For these cumulative variables, we predict both 1-hour and 6-hour accumulations.

Input dropout for operational robustness. Several autoregressive inputs are unavailable on the first forecast step: as mentioned previously, cumulative analysis variables have a value of 0 in HRES-fc0, while both IMERG and PARDIG products are currently not available operationally with an acceptable latency. Similarly, for older training years, some inputs (geostationary satellite imagery, IMERG and PARDIG) do not exist; in these cases, the corresponding input channels are filled with their training-set mean, to mask them out. To bridge the train-inference gap for autoregressive inputs, we apply stochastic input dropout during training: with probability 0.9 an input modality is masked as if it were the first rollout step (unavailable); with probability 0.02, as the second step (partially available from the previous output); and with the remaining 0.08 probability, the full input is provided (falling back to prior HRES-fc6 values for HRES-fc0 cumulative variables, as described above). This teaches the model to produce skilful forecasts regardless of which autoregressive inputs are available, removing the need for separate handling at initialization time.

Sea surface temperature (sst). As in Alet et al. (2026), missing values over land in ERA5 are replaced with the minimum value of the variable seen in a subset of the dataset. For HRES-fc0-5, we imputed this same minimum value over land for sst, using ERA5's SST validity mask at $0.25^{\circ}$, and HRES's land sea mask at $0.1^{\circ}$, to define the land mask.

Spatial sharding. Given the scale of WN3, we introduce spatial sharding of the processor mesh: the icosahedral mesh nodes are partitioned along a spatial axis (longitude by default), and gather/scatter operations across grid-to-mesh and mesh-to-grid edges are executed as local operations within each partition, with only the mesh-to-grid scatter requiring global communication. Sorting the grid-to-mesh edges by senders makes the most expensive sharding operation local, substantially reducing cross-device communication.

#### A.1.3 Training

WN3 is trained via a multi-stage curriculum that progressively increases spatial resolution and introduces additional observation modalities. Table A.1 summarises the full stage sequence and Table A.2 lists hyperparameters used for training.

<table><tr><td>#</td><td>Stage</td><td>Δ</td><td>&quot;Coarse&quot; Grid</td><td>&quot;Fine&quot; Grid</td><td>Stations</td><td>Backbone</td></tr><tr><td>1</td><td> $1^{\circ}$  pretraining (12h)</td><td>12h</td><td colspan="2"> $1^{\circ}. < 2016: ERA5; < 2023: HRES-fc0-5, Geosats, IMERG, PARDIG$ </td><td>-</td><td>Train</td></tr><tr><td>2</td><td> $1^{\circ}$  pretraining (6h)</td><td>6h</td><td colspan="2">Same as Stage 1</td><td>-</td><td>Train</td></tr><tr><td>3</td><td> $0.25^{\circ}$  pretraining</td><td>6h</td><td colspan="2"> $0.25^{\circ}. Same as Stage 1$ </td><td>-</td><td>Train</td></tr><tr><td>4</td><td>Cyclone warmup</td><td>6h</td><td colspan="2">Same as Stage 3 + Cyclones &lt; 2023</td><td>-</td><td>Frozen</td></tr><tr><td>5</td><td>Cyclone e2e</td><td>6h</td><td colspan="2">Same as Stage 4</td><td>-</td><td>Train</td></tr><tr><td>6</td><td> $0.1^{\circ}$  pretraining</td><td>6h</td><td> $0.25^{\circ}. < 2023: HRES-fc0-5, Cyclones, Geosats, IMERG, PARDIG$ </td><td> $0.1^{\circ}. < 2023: HRES-fc0-5, Geosats, IMERG, PARDIG$ </td><td>-</td><td>Train</td></tr><tr><td>7</td><td>AR finetuning ( $2\rightarrow 7$ )</td><td>6h</td><td>Same as Stage 6</td><td>Same as Stage 6</td><td>-</td><td>Train</td></tr><tr><td>8</td><td>Frozen finetuning (stations) 1</td><td>6h</td><td>Same as Stage 6</td><td>Same as Stage 6</td><td>&lt; 2023 METAR</td><td>Frozen</td></tr><tr><td>9</td><td>AR finetuning (8)</td><td>6h</td><td>Same as Stage 6, extended to &lt; 2024/26</td><td>Same as Stage 6, extended to &lt; 2024/26</td><td>-</td><td>Train</td></tr><tr><td>10</td><td>Frozen finetuning (stations) 2</td><td>6h</td><td>Same as Stage 9</td><td>Same as Stage 9</td><td>&lt; 2024/26 METAR</td><td>Frozen</td></tr></table>

Table A.1 | Training stages for WeatherNext 3 (for data start dates, see Table 1).

Progressive increase of resolution. The model begins training on ERA5 (<2016)/HRES-fc0-5 ( $\geq$ 2016) with geostationary satellite imagery, IMERG and PARDIG precipitation, and hourly sub-step analysis targets. This is initially at $1^{\circ}$ resolution with 12 h outer steps. This then decreases to 6 h steps, after which resolution is progressively increased to $0.25^{\circ}$ and finally $0.1^{\circ}$. The model is trained with two grids: "coarse" and "fine", both of which are encoded and decoded (supporting variables as input and output) at each step. All gridded variables are modelled by the coarse grid, while the fine grid separately only models the subset of variables ultimately available at $0.1^{\circ}$ resolution. In $1^{\circ}$ and $0.25^{\circ}$ stages, both grids operate at the respective stage's resolution. In the final $0.1^{\circ}$ stages, the "coarse" grid remains at $0.25^{\circ}$ while the "fine" grid is increased to $0.1^{\circ}$. Each grid resolution increase is accompanied by a scaling of the sum of message vectors in the encoder GNN to preserve the scale of the incoming signal. From $1^{\circ} \rightarrow 0.25^{\circ}$ this is $\frac{1}{4}$ and from $0.25^{\circ} \rightarrow 0.1^{\circ}$ this is $\frac{1}{25}$.

<table><tr><td>#</td><td>Stage</td><td>Peak LR</td><td>Total Steps</td><td>Gradient Norm Clipping</td></tr><tr><td>1</td><td>1° pretraining (12h)</td><td>4.95e-4</td><td>400 000</td><td>3.5</td></tr><tr><td>2</td><td>1° pretraining (6h)</td><td>7.07e-5</td><td>100 000</td><td>5.5</td></tr><tr><td>3</td><td>0.25° pretraining</td><td>7.07e-5</td><td>32 000</td><td>6.5</td></tr><tr><td>4</td><td>Cyclone warmup</td><td>7.07e-5</td><td>5 000</td><td>6.5</td></tr><tr><td>5</td><td>Cyclone e2e</td><td>7.07e-5</td><td>20 000</td><td>6.5</td></tr><tr><td>6</td><td>0.1° pretraining</td><td>7.07e-5</td><td>8 000</td><td>5.5</td></tr><tr><td>7</td><td>AR finetuning (2→7)</td><td>7.07e-6, [7.07e-7]×5</td><td>9 000</td><td>11.0</td></tr><tr><td>8</td><td>Frozen finetuning (stations) 1</td><td>7.07e-5</td><td>12 000</td><td>5.5</td></tr><tr><td>9</td><td>AR finetuning (8)</td><td>7.07e-7</td><td>1 000</td><td>11.0</td></tr><tr><td>10</td><td>Frozen finetuning (stations) 2</td><td>1.17e-5</td><td>4 000</td><td>5.5</td></tr></table>

Table A.2 | Training hyperparameters for WeatherNext 3 stages. Across all stages: the optimizer is AdamW with weight decay 0.1 and $\beta_{2}=0.95$; a cosine decay is used for the learning rate schedule, with warmup steps min(1000, 0.1 \* total steps); the batch size is 64 and the number of training samples in the FGN setup is 2.

Normalization. All input variables are normalized to unit variance and zero mean. Targets (in their potentially residual form) are similarly normalized, with the exception of the cyclone existence field and subtime analysis variables. The former is normalized by definition, while the latter are approximately normalized using the statistics of the outer-frame differences.

Cyclone finetuning. Cyclone attribute maps are introduced with a two-step process: first a warmup stage trains only the newly added output heads with the backbone frozen, then an end-to-end stage unfreezes the full model for joint optimisation.

Autoregressive finetuning. The model is finetuned with progressively longer rollouts, from 2 to 8 autoregressive steps. These phases use all previously introduced modalities as both input and target.

Frozen finetuning at high resolution. The station observation heads are trained while keeping the backbone and all other heads fixed at $0.1^{\circ}$ resolution. Frozen finetuning is interleaved with AR finetuning via a schedule: an initial frozen stage (75% of total steps) after 7AR, then the final 8AR stage, followed by a second frozen stage (25% of steps) that merges the final backbone weights from AR with the station weights from the initial frozen stage.

Data recency. The interleaving process above is done to enable finetuning up to different years, in a compute efficient manner, while maintaining causality for the different evaluations. Up to the end of the first frozen finetuning stage, the model is trained with data spanning up to the end of 2022. At 8AR, more recent data is introduced (and so is also used in the final stage of frozen finetuning). We use this to generate "splits" of the model, each trained with data up to the start of its corresponding year: <2023 (used for validation in research process), <2024 (for non-realtime evaluations), <2025, <2026 and <2026-07-01 (for the production model and realtime evaluations). For the latter two splits, IMERG Final is only available up to September 2025 so we employ the mean-masking described above for the variable's entire frame.

<table><tr><td rowspan="2">Target Variables</td><td colspan="2">&quot;Coarse&quot; grid</td><td colspan="2">&quot;Fine&quot; grid</td></tr><tr><td>Main (6h)</td><td>Subtime (1h)</td><td>Main (6h)</td><td>Subtime (1h)</td></tr><tr><td>t, u, v, q, w</td><td>1.0</td><td>-</td><td>-</td><td>-</td></tr><tr><td>z</td><td>0.2</td><td>-</td><td>-</td><td>-</td></tr><tr><td>300/500 hPa t/z; 1000 hPa u/v</td><td>-</td><td>0.1</td><td>-</td><td>-</td></tr><tr><td>2t</td><td>0.5</td><td>0.5</td><td>0.5</td><td>0.5</td></tr><tr><td>10u, 10v, 100u, 100v</td><td>0.025</td><td>0.025</td><td>0.025</td><td>0.025</td></tr><tr><td>2d, msl, sst, tcc, hcc, mcc, lcc, tp_1hr</td><td>0.05</td><td>0.05</td><td>0.05</td><td>0.05</td></tr><tr><td>tp_6hr</td><td>0.05</td><td>-</td><td>0.05</td><td>-</td></tr><tr><td>ssrd_1hr, cdir_1hr, fdir_1hr</td><td>1/60</td><td>1/60</td><td>1/60</td><td>1/60</td></tr><tr><td>ssrd_6hr, cdir_6hr, fdir_6hr</td><td>1/60</td><td>-</td><td>1/60</td><td>-</td></tr><tr><td>PARDIG 1h rain rate</td><td>0.75</td><td>-</td><td>0.75</td><td>-</td></tr><tr><td>IMERG 1h rain rate</td><td>0.543</td><td>-</td><td>0.543</td><td>-</td></tr><tr><td>Geosats mosaic (each 11 spectral channels)</td><td>0.05</td><td>-</td><td>0.05</td><td>-</td></tr><tr><td>Cyclone existence,  $V_{\text{max}}$,  $P_{\text{min}}$ </td><td>20.0</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Cyclone structure:  $R_{\text{max}}$,34/50/64-kt quadrant radii</td><td>2.0</td><td>-</td><td>-</td><td>-</td></tr></table>

Table A.3 | Per-variable loss weights across spatial and temporal representations for WeatherNext 3. Hyphens (-) indicate that the variable is not evaluated on that representation. Sparse METAR variables 2t, 2d are weighted at 1.0.

Output clipping. We noticed that in inference, some stationary pixels have increasingly unrealistic values during rollout. We traced this back to pixels going out of the training distribution, specifically for bounded variables like cloud cover. As a simple fix we clip those bounded variables during inference ([0, 1] for cloud cover, ≥ 0 for specific humidity, solar radiation and precipitation) at each step, before feeding the output auto-regressively. This simple solution prevents the occurrence of those pixel artifacts.

Computational resources. Each model seed took roughly 6.7 days of wall clock time to train. The exact hardware configuration varied depending on training stage. In total, both models required approximately 4.8 chip-years on TPUv4 and 8.9 chip-years on TPU7x chips. Generating a single ensemble member forecast takes roughly 6.3 minutes of wall clock time using 4 TPUv5p chips.

### A.2 Additional information on evaluation

#### A.2.1 CRPS

We use the biased version of the CRPS because WN3 as a multi-seed ensemble violates the assumption of i.i.d. inherent in the unbiased CRPS (Ferro et al., 2008). Further, this more accurately reflects the skill of the forecasts users would actually receive operationally rather than that of a theoretical ensemble of infinite size. We make one exception for our ENS baselines, where due to various constraints we did not have the full $50+1$ member ensemble available. We note, however, that the differences between biased and unbiased metrics for ensemble sizes of $O(50)$ are small.

#### A.2.2 Pooled CRPS

Pooled CRPS computes CRPS on fields which have undergone dimensionality-preserving spatial average- or max-pooling. Pooling regions are defined on the latitude-longitude grid to be approximately equi-area patches, defined by their size in degrees at the equator (and thus warping as latitude increases or decreases towards the poles). A pooled value is computed for a patch centred at every grid point, and so latitude-based weighting is applied when computing the overall spatial average of the pooled CRPS, to account for over-counting at higher/lower latitudes.

### A.3 Additional information on datasets

<table><tr><td>Short name</td><td>Long name</td></tr><tr><td>z</td><td>Geopotential</td></tr><tr><td>t</td><td>Temperature</td></tr><tr><td>q</td><td>Specific humidity</td></tr><tr><td>u</td><td>Zonal wind component</td></tr><tr><td>v</td><td>Meridional wind component</td></tr><tr><td>w</td><td>Vertical velocity</td></tr><tr><td>2t</td><td>2 m temperature</td></tr><tr><td>2d</td><td>2 m dewpoint temperature</td></tr><tr><td>10u</td><td>10 m zonal wind component</td></tr><tr><td>10v</td><td>10 m meridional wind component</td></tr><tr><td>100u</td><td>100 m zonal wind component</td></tr><tr><td>100v</td><td>100 m meridional wind component</td></tr><tr><td>msl</td><td>Mean sea level pressure</td></tr><tr><td>tcc</td><td>Total cloud cover</td></tr><tr><td>hcc</td><td>High cloud cover</td></tr><tr><td>mcc</td><td>Medium cloud cover</td></tr><tr><td>lcc</td><td>Low cloud cover</td></tr><tr><td> $cdir^*$ </td><td>Clear-sky direct solar radiation at surface</td></tr><tr><td> $fdir^*$ </td><td>Total-sky direct solar radiation at surface</td></tr><tr><td> $ssrd^*$ </td><td>Surface solar radiation downwards</td></tr><tr><td> $tp^*$ </td><td>Total precipitation</td></tr><tr><td> $tisr^*$ </td><td>Total incident solar radiation</td></tr></table>

Table A.4 | List of variable abbreviations and full descriptions. \* variables are cumulative and may be denoted with an accumulation period suffix (\_1hr, \_6hr) where relevant.  
Here we provide additional details for some of the datasets already mentioned in the main text.

#### A.3.1 ECMWF ENS and AIFS ENS baselines

For our 2024 evaluations, we download upper-level ENS forecasts for 00/12 initializations from TIGGE (Bougeault et al., 2010) in the native grid and interpolate it to $0.25^{\circ}$. For single-level variables, we download native grid TIGGE forecasts for 2t, 2d and 10u/v for 6 hour lead time multiples. For the hourly lead times in-between we download native grid data from MARS. For all other single level variables, we download all lead times from MARS. We then interpolate those native grid data to $0.1^{\circ}$. However, we noticed that there seems to be a difference between the forecasts downloaded from TIGGE and MARS, stemming from the fact that TIGGE forecasts are stored at a reduced resolution $^{6}$. This is evident in the hourly evaluations (Figure A.3 and Figure A.4). Since our ground truth is entirely downloaded from MARS, these discrepancies cause small spikes in error for those variables at 6h lead time multiples. Without further analysis, we can only estimate the magnitude of those spikes from the shape of the curves. For 2m temperature, which is the most affected variable, the effect is roughly 0.02K in CRPS for $0.1^{\circ}$ analysis evaluations (note that the 6-hourly step pattern in Figure A.3 is predominantly caused by another mechanism, discussed in the figure caption). Since the gap to WN3 is generally substantially larger than 0.02K, these discrepancies should not qualitatively affect the results. In Figure 2, the only impacted variable is 2m dewpoint temperature. For station evaluations, 10m wind speed seems to be most affected, with no big difference in 2m temperature and relative humidity. For wind speed the difference is on the order of 0.02 m/s CRPS, which is much smaller than the gap to WN3.

6 https://confluence.ecmwf.int/spaces/TIGGE/pages/40109876/Models

Also note that, for download efficiency, we downloaded only 48 members for ENS (without the control forecast). We use the fair CRPS for ENS 0.1° in all evaluations to account for this difference.

For the real-time 2026 evaluations we obtain all data from the ECMWF open-data program $^{7}$. The ENS data there is only provided at $0.25^{\circ}$. For AIFS ENS we use the AIFS ENS control member at t = 0 as a ground truth. This data stems from the same raw fields as the HRES-fc0 we use but is regridded differently. While we directly convert from the native O1280 reduced Gaussian grid to $0.25^{\circ}$, for AIFS the fields are first regridded to the AIFS-native O320 grid, before being interpolated to $0.25^{\circ}$. This introduces differences that affect scores meaningfully.

7 https://www.ecmwf.int/en/forecasts/datasets/open-data

#### A.3.2 Geostationary satellite mosaic.

We construct our own real-time mosaic of geostationary satellite imagery by combining data streams of several satellites, following the methodology in Agrawal et al. (2025). The composite spans 11 spectral channels across visible and infrared regimes (central wavelengths at 0.64, 0.863, 1.61, 3.83, 6.20, 7.33, 8.59, 9.62, 11.20, 12.40, and $13.30\mu \mathrm{m}$ ). While the native spatial resolution varies across instruments and channels, we regrid them all to $0.1^{\circ}$ for training WN3. The historical dataset extends back to 2016 and covers several generations of satellites and instruments; the real-time configuration currently uses the GOES-18/19, Meteosat-9/11, and Himawari-8/9 satellites.

#### A.3.3 In-situ surface observations

We build a combined hourly dataset of METAR, Mesonet (available from MADIS) and ICOADS (Research Data Archive at NCAR and NOAA NCEI, 2016) for training starting in June 2001. For Mesonet, which provides some sub-hourly observations, if more than one observation is available per hour for a given station, we pick the observation closest to the hour. For METAR and Mesonet we use the quality control flags provided with the data to filter out bad-quality observations. For ICOADS, no such flags are provided. However, we noticed clear outliers. To remove those, we first enforce rough physical bounds: -20 to 40°C for temperature and dewpoint, and 0 to 50 m/s for wind speed. Second, we then apply a departure check from ERA5 for all three datasets, where data points that deviate more than 5°C, or 5 m/s are removed. This only applies to training. For evaluation, we only remove data based on the provided quality control flags. We hold out 5% of METAR and Mesonet stations randomly from training, which we then use for independent evaluation.

![](images/31ba8892d3d06f753b403fc427b4f0d44fbb15f309bd2e08440bb55e902b82e4.webp)  
Figure A.1 | Distribution of in-situ observations for 1 January 2024 00 UTC. (a) METAR, Mesonet and ICOADS stations. Hold-out stations with outline. (b) Rain-gauge observations.

#### A.3.4 Elevation and land-sea mask

To make predictions using the trained station head at any location in the globe, we need to provide the appropriate metadata: latitude, longitude, elevation and land/sea. For elevation, we create a global $0.05^{\circ}$ elevation map by reprojecting the Global Multi-resolution Terrain Elevation Data (Danielson and Gesch, 2011). For the land-sea mask we use the ESA WorldCover 10m v200 dataset (Zanaga et al., 2022). The reprojection is done by taking the mean of the high-resolution datasets, so that each $0.05^{\circ}$ grid point represents the grid box average.

#### A.3.5 IMERG

NASA's Integrated Multi-satellitE Retrievals for GPM (IMERG) product (Huffman et al., 2023) (IMERG) is a widely used precipitation estimate based on microwave and infrared observations from the GPM constellation. Specifically, we use IMERG Final, which has been additionally calibrated against gauge observations. IMERG is available at $0.1^{\circ}$ spatial and 30 minute temporal resolution, which we sum to hourly accumulations for model training. Note that the $0.1^{\circ}$ grid used by IMERG and WN3 are offset by $0.05^{\circ}$ longitudinally, requiring us to linearly interpolate the dataset. This is only done for training. For evaluation we interpolate all forecasts to the native IMERG grid. We use IMERG starting in 2000. Due to IMERG's transition to v08, IMERG Final is currently only available until September 2025 $^{8}$.

8 https://gpm.nasa.gov/data/news/imerg-v08-transition-schedule

#### A.3.6 PARDIG

We developed our own global precipitation estimate, called PARDIG (Precipitation AI Reanalysis - Densely Inferred GPM). This is based on a separately trained model with architecture similar to WN3, albeit with no noise injection. The input to this model is a 4 hour window of geostationary satellite data, ERA5/HRES pressure level and surface variables, and a mosaic of microwave sounder data; the target of the model is the GPM CORRA measurements (Grecu et al., 2016) at the two hour window centred within the input window. The CORRA product uses a combination of microwave and radar measurements from the core observatory satellite in the GPM program. This satellite is in low Earth orbit and thereby provides sparse data points. The precipitation estimation model uses a similar sparse output head architecture that is used for WN3's station head (targeting a binned probability distribution). After training, this enables us to make predictions globally. We create $0.1^{\circ}$ predictions of instantaneous rain rate every 15 minutes, and then sum those to produce an hourly dataset starting in 1999, which then is used as a target for WN3. In preliminary evaluations we find this precipitation estimate to be substantially more skillful when evaluated against ground-based radar or rain gauges compared to IMERG Final. Further details will be provided in an upcoming paper.

#### A.3.7 MRMS

For evaluation, we also use the Multi Radar Multi Sensor (MRMS) Quantitative Precipitation Estimate Pass-2 product for independent evaluation (NOAA National Severe Storms Laboratory and NCEP, 2024). This provides hourly precipitation estimates derived mainly from radar but calibrated against rain gauges. We exclude areas with a low radar quality index for evaluation to ensure we are using the highest quality data. We further restrict the evaluation to a spatial domain spanning latitudes $24^{\circ}$ N to $50^{\circ}$ N and longitudes $126^{\circ}$ W to $65^{\circ}$ W.

#### A.3.8 IBTrACS gridded fields

We follow the approach used in Alet et al. (2026) to convert IBTrACS data (Knapp et al., 2010; Gahtan et al., 2024) into gridded targets for WN3, with two small modifications. Alet et al. (2026) used an imputation approach for the wind quadrant radii: for each wind threshold (34kt, 50kt and 64kt), if at least one quadrant radius is not NaN, the rest of the quadrant radii were imputed to the mean of the available quadrant radii. If all of them were NaN, they were all set to zero. We modified this approach, by removing the mean-imputation and only setting a NaN to a zero if the maximum sustained wind speed of the cyclone is below the corresponding wind threshold, i.e. if we can unambiguously determine that the NaN represents a zero quadrant radius. In addition, we perform temporal interpolation on the IBTrACS dataset, to bring it to a 1-hourly resolution, before gridding it. To interpolate the cyclone position, we perform the linear interpolation in 3D Euclidean coordinates and project back to longitude and latitude, while performing regular linear interpolation for the rest of the scalar variables. Finally, the interpolation may introduce unphysical combinations of wind speeds and quadrant radii, e.g. if at an interpolated time the wind speed drops below 34kt, then all 34kt radii should be set to zero. This happens relatively infrequently but we nonetheless account for it by enforcing physical consistency on the ground truth 1-hourly IBTrACS data, following the approach outlined in Alet et al. (2026).

Relative CRPS: Upper level variables @0.25°  
![](images/5608e9aa19c11920de2732709ac0989c827d6a80caabf06a33ea6a61f567ce74.webp)  
Figure A.2 | Relative CRPS difference with respect to WN3. (top) Variables evaluated at 0.25°. (bottom) Variables evaluated at 0.1°. Additionally, WN3 and WN2 evaluated at common grid points (0.5°; dashed lines) to separate the effect of regridding WN2 from 0.25° to 0.1° from pure model skill. Note that for WN3, the differences are indiscernible. For WN2 the largest differences are for 2t and msl at early lead hours, indicating that there is a substantial penalty from regridding. However, even when removing this penalty, WN3 still outperforms WN2 on those variables. Note that not all variables are available for WN2 and we did not download msl for ENS. 00/12 UTC initializations for 2024.

Single-level 0.1° CRPS: HRES-fc0 ground truth  
![](images/92e3b4ad29c4b9106e17dd7e0afcb8bebd37cb3d8ea44bc17739d7f8af090f82.webp)  
Figure A.3 | Hourly CRPS for single-level variables for the first 48h lead time with HRES-fc0-5 ground truth. The general step shape of the plots, with a substantial step change every 6 hours, is explained by the fact that the ground truth goes from being a continuous HRES forecast trajectory for the first 5 hours to a new analysis state at the next 6h multiple. For 2m temperature, 2m dewpoint, and all wind variables, there is an additional contribution to the spike at 6h multiples which is explained in Section A.3.1. We did not have ENS data available for some variables. 00/12 UTC initializations for 2024.

(a) 2m temperature  
![](images/d41f226f7f9ef4450dbd36a5e66780ed7b4f3f91cb477e76e163a449460c1239.webp)

CRPS against held-out METAR stations  
![](images/d6cdf99a34138a6a3c5a052706a4dd8830db15efbce8c6f1a457c9ffd4b057f7.webp)

![](images/864039511a002409e9d7b0d4233b7e261bc374bcc83fc61d06ced2d33505439c.webp)

WN3 (station head)
WN3 (0.1° analysis)
ENS 0.1°

Figure A.4 | Hourly station evaluations against held-out METAR stations. ENS exhibits some spikes in CRPS at 6 hour intervals as discussed in Section A.3.1. WN3 0.1° analysis predictions show an initially large CRPS which is likely due to a mismatch between the initial conditions and the station observations. As ensemble spread is introduced, CRPS sharply improves. 00/12 UTC initializations for 2024.  
![](images/1eb278a76fc49483b92388f39fb367b8cbf344336fdccb4057da5842028bb898.webp)

(b) 2m relative humidity  
![](images/80911ddf1f72af3e2c73bbc0a1c353707e0f812cde6aba1713ee1fc4634a11f6.webp)  
Figure A.5 | Difference between training and hold-out station sets. WN2 and ENS are not specifically optimized for stations. For this reason, we should expect no difference in skill between the two sets. The results show that for those models the training set has a slightly higher error. These differences are simply random in our limited sample size. For the WN3 station head, the two sets have almost equal CRPS for 2m temperature, and slightly lower for 2m relative humidity, indicating that WN3 does, in fact, overfit to the training set.

Brier score evaluated against precipitation product  
![](images/b5b0c73e9d4dc0734e15358b656e88622272be6fe82f5ab42ec251dde0cd1b30.webp)  
Figure A.6 | Relative precipitation Brier scores for ENS, WN3 (IMERG head), and WN3 (PARDIG head) relative to WN2 (reference at 0.0; negative is better). Results are broken down by accumulation thresholds (0.2, 1.0, and 4.0 mm; columns) and ground truth sources (IMERG, MRMS, and rain gauges; rows). Both WN3 configurations outperform WN2 and ENS across all thresholds and leads. The IMERG-trained head achieves the lowest Brier score against IMERG, whereas the PARDIG head achieves the highest skill against independent MRMS radar and rain gauge observations.

![](images/d36265be1e19fd56ae96e085487b8c3e09e565d944ed2d697fd202a61587f54d.webp)  
CRPS evaluated against IMERG

![](images/7063b1b3d49e85baa153b8d9fac91118349b712dfc2ca5e2f25aeb613a93f1c2.webp)

![](images/fc9d539eff6fe0b779fea33ac097fb5b1d97ba5bede0c09f7c90d00ef4d37e43.webp)  
Figure A.7 | Comparison of precipitation CRPS skill for WN3 running on an hourly and 6-hourly update cycle under an assumed 7-hour operational pipeline latency. At 01, 07, 13, and 19 UTC issue times (shown in bold), both setups retrieve the identical nominal forecast (e.g., the 00 UTC run when queried at 07 UTC), resulting in identical skill. The performance divergence peaks at 00, 06, 12, and 18 UTC issue times, where the hourly model benefits from a 5-hour freshness advantage (e.g., retrieving a 05 UTC run at 12 UTC versus the 00 UTC run required by the 6 hourly model).

Tropical cyclone spread-skill evaluation

![](images/d6c5295c75bdc8d02a58b18b11e97c3e8721db8d88248501150f5b69f9ca6b37.webp)

![](images/d3e46d9512afa2e2653d6e323eec41638452834ece1243c6ec26e252e888c6aa.webp)  
Figure A.8 | Comparison of WN3 and WN2 on global paired homogeneous evaluation, showing spread-skill scores for position and intensity. A perfectly calibrated model should have a spread-skill ratio of 1 (dashed line). In terms of position, spread skill is slightly worse at early lead times and slightly better at longer lead times, compared to WN2. For intensity, we generally observe under-spreading in WN3.

![](images/c9206d6c81ca0c95b061e80d00bc5924801f56f6eaaa51dd20737ad8e4f1e28c.webp)  
Figure A.9 | Comparison of WN3 and WN2 on global paired homogeneous cyclone forecasting evaluation, showing skill (MAE) and spread-skill scores for quadrant radii. A perfectly calibrated model should have a spread-skill ratio of 1 (dashed line). We average metrics across all four quadrants for a given threshold. WN3 shows modest improvements in terms of quadrant radius MAE across all three thresholds. However, it is also generally more under-spread for 34kt and 50kt quadrant radii predictions compared to WN2. For 64kt quadrant radii, WN3 is slightly more (less) under-spread at the earlier (later) lead times.

Tropical cyclone wind radii extent evaluation

Relative CRPS: Upper level variables @0.25°  
![](images/d993efcbabc866329dc496837b8f0092f5e41ad9b372f32de3eb9d84ecfe16c4.webp)  
Figure A.10 | As Figure A.2 but for real-time evaluation from July 1 to August 11 2026 (00/12 UTC initializations). Note that the $0.5^{\circ}$ evaluation (dashed) has little effect on AIFS ENS. This is likely due to the differences in interpolation described in Section A.3, meaning that the $0.1^{\circ}$ HRES-fc0-5 ground truth used does not match the AIFS ENS initial conditions, even at $0.5^{\circ}$ "intersecting" points. For this reason, we also added AIFS ENS evaluated against the AIFS ENS control fc0 at $0.25^{\circ}$ as ground truth (dotted). Here, the CRPS drops substantially. Note that we did not run evaluations at $0.25^{\circ}$ for AIFS ENS for ssrd.

WN3 0.1° fine-grid analysis output visualizations (24-h lead time)  
2m temperature  
![](images/ec16b4b4d5dbf3bf3f8b304937469fbbe0db2f8ceee6872054dc30c72a9ab65d.webp)  
10m u component of wind

![](images/ce120adb048d44499b6341a09585081a36677330d2f9d6b9564ebb2b1e7aaf72.webp)

![](images/bb9e2e8dc69bda7d46e3ace83c6473ca27007ad1f60b95b4cb0817e508fefc0e.webp)  
Surface solar radiation downwards

![](images/33cb2d0e2ec7f6f17ce9ecc5597891dca8011d07021391df73ca8f3f16db2c8f.webp)  
Total cloud cover

![](images/09cd9aff58ccc60433179df6d97ba75a8fb64232b440323081e7f4d79dadb79b.webp)

![](images/8b7ef3c4bd4857a35c3a5decdac4c3f3f9a7ae5b365bb8e60db5c5809be7f514.webp)  
Figure A.11 | Visualizations of the 0.1° analysis output for a single sample for several single-level variables. 24h forecast initialized at July 1 2026 00 UTC.

![](images/cec0a5fe5c5d8f683d6a55ec47fe9c6f741d283b6ef8b5d007ec69193cf8649a.webp)  
Figure A.12 | Visualizations of the PARDIG (top) and IMERG (bottom) output heads, showing two samples, the ensemble mean and the ensemble median. 24h forecast of 1h precipitation accumulation initialized at July 1 2026 00 UTC.

WN3 station head visualizations

![](images/644c02a515301199669ed9d96cecd564569b2deb3e6c2586dcd435e244d5e9ef.webp)  
Figure A.13 | Visualizations of the 0.05° station head predictions for the United States (top two rows) and the Alpine region (bottom two rows). Left column shows an individual sample, right column shows the ensemble mean. 24h forecast initialized at July 1 2026 00 UTC.
