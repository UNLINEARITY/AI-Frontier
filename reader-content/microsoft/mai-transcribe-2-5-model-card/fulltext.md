---
id: microsoft:mai-transcribe-2-5-model-card
title: MAI-Transcribe-2.5 Model Card
source_url: https://microsoft.ai/news/mai-transcribe-2-5/
source_sha256: 9eeb03c341e6535fd41c441d8e52a3d5f0a0a050c3b92ba7a836a21f70769eeb
ocr_sha256: cc6359369e0f480534245fb22a92d7303cf3b292e0e32512ec3457fb97cbb1ca
---

# MAI-Transcribe-2.5 Model Card

Last updated: December 1, 2026

## Model summary

MAI-Transcribe-2.5 is the newest model in our speech-to-text family. It makes fewer errors than MAI-Transcribe-2 in every language we benchmark, separates speakers more accurately, and now covers 65 languages with automatic language detection for multilingual recordings. Keyword biasing accepts up to 10,000 words, so a full product catalog, customer list, or clinical vocabulary can guide a single transcription.

## Overview

### About this model

MAI-Transcribe-2.5 is a speech-to-text model built in-house by the Microsoft AI team. It transcribes reliably across 65 languages, accents, speaking styles, and noisy environments. It powers video captions, meeting transcription, accessibility tools, call analysis, content creation workflows, and voice agents. Speaker diarization separates and labels each speaker in a recording, and word-level timestamps show exactly who spoke and when. Keyword biasing makes transcription domain-aware, so industry and scientific terms, proper names, and other specialized vocabulary come out right.

### Key capabilities

- Lowest mean error rate in our 21-language accuracy benchmark, with lower WER than MAI-Transcribe-2 in all 21 languages.

- Transcription across 65 languages, with automatic language identification that also handles multilingual recordings.

- Improved speaker diarization that identifies and separates multiple speakers within the same audio recording.

- Keyword biasing with up to 10,000 words to recognize domain-specific terminology, abbreviations, and ambiguous terms.

- Word-level timestamps with precise timing for every word, enabling alignment, search, and editing workflows.

- Configurable transcription style. Verbatim captures speech exactly as spoken, including fillers and false starts, for compliance and analysis. Clean removes disfluencies for readable captions, notes, and published transcripts.

- Holds up in noisy, real-world conditions and across diverse accents and dialects.

- Faster inference with lower latency, especially for long-form audio, with up to 10× faster processing than competitors.

## Performance and quality

### Best transcription accuracy across 21 languages

On our 21-language accuracy benchmark, MAI-Transcribe-2.5 has the best average rank (1.05) and the lowest mean error rate (7.45%). That is about 22% fewer errors than MAI-Transcribe-2 (9.50%). It has the lowest error rate in 20 of the 21 languages. The exception is English, where ElevenLabs Scribe v2 scores 2.75% against 3.01% for MAI-Transcribe-2.5.

**MAI Transcribe 2.5 has the lowest average error rate across 21 languages**

Word error rate (WER) by language on David AI's multilingual leaderboard, with character error rate (CER) for Japanese, Korean, Thai and Chinese. Separated audio channels. Lower is better; darker cells are lower within each column.

Lower □□□□□ Higher error rate

<table><tr><td>Model</td><td>Avg. rank</td><td>Mean</td><td>AR WER</td><td>BN WER</td><td>DE WER</td><td>EN WER</td><td>ES WER</td><td>FR WER</td><td>HI WER</td><td>ID WER</td><td>IT WER</td><td>JA CER</td><td>KO CER</td><td>MR WER</td><td>PT WER</td><td>RU WER</td><td>TA WER</td><td>TE WER</td><td>TH CER</td><td>TL WER</td><td>TR WER</td><td>VI WER</td><td>ZH CER</td></tr><tr><td>MAI Transcribe 2.5</td><td>1.05</td><td>7.45</td><td>7.58</td><td>13.70</td><td>4.64</td><td>3.01</td><td>3.59</td><td>5.21</td><td>5.32</td><td>7.30</td><td>5.28</td><td>4.55</td><td>2.95</td><td>8.58</td><td>5.04</td><td>6.87</td><td>22.62</td><td>22.93</td><td>4.19</td><td>9.47</td><td>5.02</td><td>5.31</td><td>3.20</td></tr><tr><td>MAI Transcribe 2</td><td>2.38</td><td>9.50</td><td>9.59</td><td>15.99</td><td>6.39</td><td>4.20</td><td>4.92</td><td>7.25</td><td>8.76</td><td>8.91</td><td>7.09</td><td>5.64</td><td>4.10</td><td>11.63</td><td>6.07</td><td>8.09</td><td>25.62</td><td>28.83</td><td>5.33</td><td>12.52</td><td>6.95</td><td>7.02</td><td>4.60</td></tr><tr><td>Scribe v3</td><td>5.67</td><td>14.02</td><td>22.65</td><td>18.82</td><td>7.68</td><td>3.22</td><td>5.08</td><td>12.28</td><td>15.60</td><td>15.47</td><td>9.92</td><td>6.53</td><td>5.11</td><td>21.55</td><td>8.26</td><td>16.59</td><td>35.73</td><td>44.53</td><td>7.04</td><td>14.72</td><td>10.76</td><td>8.37</td><td>4.59</td></tr><tr><td>Scribe v2</td><td>6.05</td><td>14.26</td><td>19.23</td><td>19.80</td><td>7.44</td><td>2.75</td><td>5.22</td><td>12.61</td><td>17.85</td><td>14.98</td><td>9.85</td><td>7.01</td><td>6.19</td><td>22.13</td><td>8.27</td><td>15.94</td><td>40.93</td><td>44.27</td><td>7.23</td><td>16.74</td><td>7.27</td><td>9.34</td><td>4.36</td></tr><tr><td>Nemotron 3.5 Transcribe</td><td>6.95</td><td>14.72</td><td>15.58</td><td>22.56</td><td>8.59</td><td>4.93</td><td>5.39</td><td>12.35</td><td>11.17</td><td>18.06</td><td>9.18</td><td>7.33</td><td>5.04</td><td>19.76</td><td>8.78</td><td>12.88</td><td>39.23</td><td>35.32</td><td>7.69</td><td>30.18</td><td>13.03</td><td>15.30</td><td>6.84</td></tr><tr><td>Grok Voice Transcribe 2.0</td><td>8.19</td><td>9.36</td><td>16.21</td><td>—</td><td>7.99</td><td>3.91</td><td>5.66</td><td>11.20</td><td>11.15</td><td>11.32</td><td>10.45</td><td>6.48</td><td>4.43</td><td>—</td><td>8.07</td><td>10.34</td><td>—</td><td>—</td><td>7.03</td><td>15.73</td><td>14.35</td><td>9.05</td><td>5.72</td></tr><tr><td>Azure LLM Speech</td><td>8.52</td><td>14.72</td><td>18.72</td><td>—</td><td>9.01</td><td>4.20</td><td>8.27</td><td>15.71</td><td>13.10</td><td>14.60</td><td>10.66</td><td>8.69</td><td>5.81</td><td>19.60</td><td>8.34</td><td>14.26</td><td>43.34</td><td>39.20</td><td>11.62</td><td>16.06</td><td>12.99</td><td>11.74</td><td>8.58</td></tr><tr><td>Gemini 3.5 Transcribe</td><td>8.71</td><td>13.76</td><td>23.40</td><td>18.34</td><td>10.95</td><td>4.81</td><td>7.16</td><td>13.19</td><td>15.71</td><td>14.33</td><td>11.16</td><td>7.55</td><td>5.77</td><td>18.20</td><td>8.78</td><td>14.28</td><td>—</td><td>37.97</td><td>10.06</td><td>17.90</td><td>14.82</td><td>11.11</td><td>9.70</td></tr><tr><td>Muse Voice Transcribe 1.0</td><td>10.10</td><td>15.42</td><td>20.55</td><td>17.06</td><td>14.26</td><td>5.87</td><td>10.43</td><td>18.09</td><td>11.63</td><td>15.32</td><td>12.94</td><td>7.59</td><td>5.81</td><td>19.61</td><td>12.39</td><td>—</td><td>32.70</td><td>46.66</td><td>8.86</td><td>17.25</td><td>14.49</td><td>11.51</td><td>5.38</td></tr><tr><td>Voxtral Small Transcribe 3.0</td><td>10.52</td><td>26.08</td><td>26.35</td><td>66.79</td><td>9.88</td><td>3.70</td><td>7.86</td><td>14.34</td><td>89.09</td><td>17.84</td><td>10.94</td><td>9.78</td><td>7.08</td><td>35.55</td><td>11.51</td><td>14.08</td><td>29.97</td><td>35.31</td><td>10.89</td><td>75.93</td><td>48.60</td><td>14.17</td><td>7.93</td></tr><tr><td>GPT-Transcribe</td><td>10.52</td><td>16.16</td><td>22.20</td><td>24.23</td><td>13.90</td><td>5.79</td><td>10.06</td><td>15.82</td><td>13.22</td><td>15.79</td><td>12.78</td><td>8.10</td><td>6.98</td><td>20.97</td><td>11.22</td><td>15.65</td><td>33.25</td><td>39.41</td><td>10.40</td><td>20.79</td><td>16.97</td><td>14.14</td><td>7.79</td></tr></table>

### Consistently high quality across 64 FLEURS languages

On the FLEURS benchmark (test split, language specified), MAI-Transcribe-2.5 reaches a mean word error rate of 4.5% across 64 languages. ElevenLabs Scribe v3 follows at 5.2%, then Gemini 3.5 Transcribe at 6.5% and GPT-Transcribe at 12.4%. Serbian is left out of the average because the models output it in different scripts, which makes WER unreliable.

**MAI Transcribe 2.5 has the lowest word error rate on FLEURS across 64 languages**

Mean per-example word error rate (WER) on the FLEURS test split, with the spoken language specified. Lower is better.

![](images/f29d8e25f0a69880d33b6c478a79add9899a21ec3c976386cc88dfb48623dc10.webp)  
Serbian is excluded from the average because models output different scripts. Whisper large-v3 does not support Odia and is scored at 0% for that language.

### Knowing who said what

Across our diarization and multi-speaker evaluations, MAI-Transcribe-2.5 is consistently one of the best models at working out who said what. On the David.ai ASR benchmark, MAI-Transcribe-2.5:

- is among the models with the lowest diarization error rate (DER). Its overall DER is 21.23%, third behind two NVIDIA Nemotron models and ahead of ElevenLabs Scribe, pyannote, Gemini, and Azure LLM Speech.

- leads on cpWER (concatenated minimum-permutation word error rate), which scores transcription and speaker attribution together. It captures how well the model transcribes what each speaker said.

Compared with MAI-Transcribe-2, overall DER falls from 22.85% to 21.23% and the average rank across languages improves from 6.38 to 4.62. Per-language DER for MAI-Transcribe-2.5 ranges from 18.05% in Thai to 25.27% in Korean. For call center interactions, podcasts, and meetings, getting the speaker right is as important as getting the words right.

<table><tr><td colspan="24">MAI Transcribe 2.5 is among the models with the lowest diarization error rate</td></tr><tr><td colspan="24">Overall diarization error rate (DER) by language on David AI&#x27;s leaderboard, all overlap levels. Lower is better; darker cells are lower within each column.</td></tr><tr><td>Lower</td><td colspan="23">Higher error rate</td></tr><tr><td>Model</td><td>Avg. rank</td><td>Overall</td><td>AR</td><td>BN</td><td>DE</td><td>EN</td><td>ES</td><td>FR</td><td>HI</td><td>ID</td><td>IT</td><td>JA</td><td>KO</td><td>MR</td><td>PT</td><td>RU</td><td>TA</td><td>TE</td><td>TH</td><td>TL</td><td>TR</td><td>VI</td><td>ZH</td></tr><tr><td>Nemotron 3.5 Transcribe</td><td>2.00</td><td>18.45</td><td>17.43</td><td>15.48</td><td>14.60</td><td>16.59</td><td>17.84</td><td>18.13</td><td>17.29</td><td>21.18</td><td>21.95</td><td>22.20</td><td>19.35</td><td>18.33</td><td>15.76</td><td>17.17</td><td>14.86</td><td>17.53</td><td>12.08</td><td>21.76</td><td>17.83</td><td>29.06</td><td>22.89</td></tr><tr><td>Nemotron 3 Diarization</td><td>2.43</td><td>18.38</td><td>17.44</td><td>15.53</td><td>14.62</td><td>16.54</td><td>17.87</td><td>18.16</td><td>17.32</td><td>21.19</td><td>21.94</td><td>22.20</td><td>19.32</td><td>18.40</td><td>15.75</td><td>17.21</td><td>14.88</td><td>17.10</td><td>12.30</td><td>21.76</td><td>17.85</td><td>27.35</td><td>23.02</td></tr><tr><td>MAI Transcribe 2.5</td><td>4.62</td><td>21.23</td><td>20.94</td><td>18.81</td><td>18.99</td><td>20.41</td><td>22.02</td><td>21.38</td><td>19.73</td><td>24.28</td><td>22.34</td><td>24.61</td><td>25.27</td><td>19.96</td><td>21.15</td><td>22.55</td><td>19.10</td><td>22.18</td><td>18.05</td><td>21.95</td><td>19.75</td><td>23.32</td><td>19.64</td></tr><tr><td>Scribe v2</td><td>5.81</td><td>23.37</td><td>20.72</td><td>23.31</td><td>20.65</td><td>20.82</td><td>20.07</td><td>23.31</td><td>23.96</td><td>25.25</td><td>20.13</td><td>36.04</td><td>33.05</td><td>20.83</td><td>20.39</td><td>20.79</td><td>18.90</td><td>22.26</td><td>26.32</td><td>21.40</td><td>18.66</td><td>23.32</td><td>29.37</td></tr><tr><td>Scribe v3</td><td>5.95</td><td>23.39</td><td>21.71</td><td>22.93</td><td>20.88</td><td>20.67</td><td>20.15</td><td>23.71</td><td>23.07</td><td>23.78</td><td>20.47</td><td>34.88</td><td>33.24</td><td>20.83</td><td>20.67</td><td>20.93</td><td>18.43</td><td>23.92</td><td>26.13</td><td>20.99</td><td>19.22</td><td>23.04</td><td>30.38</td></tr><tr><td>MAI Transcribe 2</td><td>6.38</td><td>22.85</td><td>20.81</td><td>20.06</td><td>20.93</td><td>22.41</td><td>22.05</td><td>22.97</td><td>20.11</td><td>24.39</td><td>20.49</td><td>31.36</td><td>29.50</td><td>21.09</td><td>22.22</td><td>22.41</td><td>17.38</td><td>23.15</td><td>27.37</td><td>22.06</td><td>20.64</td><td>23.69</td><td>23.90</td></tr><tr><td>Grok Voice Transcribe 2.0</td><td>9.67</td><td>24.69</td><td>21.52</td><td>—</td><td>23.12</td><td>22.25</td><td>20.60</td><td>25.26</td><td>18.79</td><td>23.60</td><td>19.74</td><td>47.49</td><td>29.56</td><td>—</td><td>24.20</td><td>22.01</td><td>—</td><td>—</td><td>36.65</td><td>19.87</td><td>19.83</td><td>22.44</td><td>19.56</td></tr><tr><td>Gemini 3.5 Transcribe</td><td>12.48</td><td>28.76</td><td>29.24</td><td>25.13</td><td>27.49</td><td>26.99</td><td>30.59</td><td>30.80</td><td>29.21</td><td>29.40</td><td>23.90</td><td>36.40</td><td>33.89</td><td>26.39</td><td>23.24</td><td>26.00</td><td>—</td><td>26.80</td><td>29.23</td><td>30.51</td><td>24.90</td><td>32.93</td><td>32.29</td></tr><tr><td>Voxtral Mini Transcribe 3.0</td><td>13.43</td><td>30.73</td><td>32.33</td><td>26.01</td><td>28.56</td><td>30.68</td><td>30.88</td><td>31.12</td><td>31.54</td><td>32.24</td><td>28.85</td><td>41.40</td><td>37.37</td><td>28.16</td><td>28.84</td><td>29.73</td><td>22.33</td><td>28.40</td><td>32.86</td><td>30.17</td><td>26.26</td><td>32.50</td><td>34.84</td></tr><tr><td>Azure LLM Speech</td><td>13.57</td><td>30.95</td><td>28.28</td><td>—</td><td>27.65</td><td>28.40</td><td>29.43</td><td>28.39</td><td>27.02</td><td>32.48</td><td>30.04</td><td>40.50</td><td>39.54</td><td>31.82</td><td>31.70</td><td>31.61</td><td>27.43</td><td>33.93</td><td>31.22</td><td>28.25</td><td>25.57</td><td>32.35</td><td>32.51</td></tr><tr><td>Voxtral Small Transcribe 3.0</td><td>14.00</td><td>30.91</td><td>33.81</td><td>25.54</td><td>28.82</td><td>31.00</td><td>31.15</td><td>31.48</td><td>31.81</td><td>32.61</td><td>29.65</td><td>40.98</td><td>37.49</td><td>27.72</td><td>28.93</td><td>30.00</td><td>22.50</td><td>28.23</td><td>31.05</td><td>30.26</td><td>26.18</td><td>32.68</td><td>37.53</td></tr><tr><td>Muse Voice Transcribe 1.0</td><td>17.10</td><td>35.91</td><td>32.89</td><td>29.28</td><td>34.92</td><td>38.42</td><td>38.26</td><td>38.72</td><td>32.74</td><td>37.77</td><td>34.46</td><td>41.32</td><td>42.08</td><td>33.92</td><td>38.53</td><td>—</td><td>28.94</td><td>33.59</td><td>33.08</td><td>39.15</td><td>32.42</td><td>41.35</td><td>36.94</td></tr><tr><td>AssemblyAI STT 3.7</td><td>17.43</td><td>36.37</td><td>33.88</td><td>—</td><td>28.33</td><td>26.23</td><td>26.60</td><td>28.73</td><td>60.88</td><td>—</td><td>25.15</td><td>42.22</td><td>41.46</td><td>52.56</td><td>31.24</td><td>37.14</td><td>—</td><td>—</td><td>—</td><td>—</td><td>32.53</td><td>40.94</td><td>35.48</td></tr><tr><td>Reson8 Rumble-2</td><td>17.48</td><td>39.79</td><td>38.64</td><td>51.30</td><td>32.49</td><td>35.89</td><td>37.11</td><td>36.61</td><td>51.43</td><td>37.41</td><td>35.90</td><td>41.36</td><td>40.00</td><td>49.71</td><td>36.18</td><td>36.26</td><td>50.28</td><td>—</td><td>39.54</td><td>37.23</td><td>30.20</td><td>40.34</td><td>36.37</td></tr><tr><td>gpt-4o-transcribe-diarize</td><td>18.14</td><td>37.55</td><td>32.80</td><td>31.47</td><td>37.93</td><td>39.79</td><td>39.59</td><td>38.99</td><td>33.95</td><td>40.20</td><td>35.40</td><td>43.90</td><td>42.64</td><td>34.79</td><td>40.54</td><td>40.28</td><td>30.55</td><td>37.55</td><td>37.55</td><td>39.98</td><td>32.82</td><td>41.11</td><td>37.35</td></tr><tr><td>Voxtral Mini Transcribe 2.0</td><td>18.14</td><td>33.14</td><td>37.91</td><td>—</td><td>28.88</td><td>31.20</td><td>31.63</td><td>31.91</td><td>33.08</td><td>—</td><td>31.49</td><td>41.39</td><td>37.28</td><td>—</td><td>29.63</td><td>30.17</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>32.28</td></tr></table>

### Keyword biasing with up to 10,000 words

Acronyms, product names, and people's names are some of the hardest things to transcribe and format correctly. Keyword biasing lets you tell the model which terms to expect, so it detects them in the audio and spells them the way you need. MAI-Transcribe-2.5 accepts keyword lists of up to 10,000 words, large enough for an entire product catalog, a customer directory, or a medical formulary.

## Use cases

### Key use cases

<table><tr><td>Use case</td><td>Scenario</td><td>Solution</td></tr><tr><td>Contact center transcription</td><td>A contact center needs accurate transcripts of every customer call for quality assurance, agent coaching, and compliance.</td><td>Transcribe calls with diarization to separate agent and customer turns, and apply keyword biasing for product, policy, and account terminology.</td></tr><tr><td>Clinical note taking</td><td>A healthcare provider wants clinicians to spend less time on documentation after patient visits.</td><td>Transcribe consultations with keyword biasing for medications, procedures, and clinical terms, using diarization to distinguish clinician from patient before generating structured notes.</td></tr><tr><td>Meeting transcription</td><td>An enterprise wants searchable, attributed records of internal meetings.</td><td>Transcribe recordings with speaker labels and word-level timestamps, producing transcripts ready for summarization and action-item extraction.</td></tr><tr><td>Sales conversation intelligence</td><td>A revenue team analyzes sales calls to track objections, competitor mentions, and coaching opportunities.</td><td>Transcribe calls with speaker separation and word-level timing so keywords and talk-time ratios can be measured per participant.</td></tr><tr><td>Voice agent transcripts and evaluation</td><td>A team operating voice agents needs reliable transcripts to evaluate, debug, and improve agent behavior.</td><td>Transcribe recorded agent sessions with speaker labels and timestamps to score task completion, interruptions, and error cases.</td></tr><tr><td>Video subtitling and localization</td><td>A video platform needs subtitles for uploaded content and a base for translation.</td><td>Transcribe full video audio with word-level timestamps to produce precisely aligned subtitle tracks ready for localization.</td></tr><tr><td>Accessibility and compliance</td><td>An organization must make audio content accessible to deaf and hard-of-hearing users.</td><td>Transcribe meetings, announcements, and media to provide text alternatives that support accessibility regulations and inclusive access.</td></tr><tr><td>Media archiving and search</td><td>A media company needs searchable metadata across a large video and audio archive.</td><td>Transcribe files in bulk, generating time-aligned, speaker-attributed transcripts that make archives searchable down to the word.</td></tr><tr><td>E-learning and lecture capture</td><td>An education platform provides transcripts and captions for course content.</td><td>Process prerecorded lectures into text transcripts, using keyword biasing to capture technical and scientific terminology.</td></tr><tr><td>Podcast and content production</td><td>A studio needs transcripts to power show notes, clips, and text-based audio editing.</td><td>Generate speaker-labeled transcripts with word-level timing so editors can cut, quote, and repurpose audio directly from text.</td></tr><tr><td>Legal and financial documentation</td><td>A legal or financial services provider needs accurate records of hearings, depositions, and advisory calls.</td><td>Transcribe with keyword biasing for legal and financial terminology and diarization to attribute each statement to the correct speaker.</td></tr><tr><td>Dictation and voice notes</td><td>A productivity application lets users capture notes, emails, and reports by voice.</td><td>Transcribe short-form audio quickly and accurately, with keyword biasing for user-specific names and jargon.</td></tr><tr><td>Live captions</td><td>A virtual event platform provides near-real-time captions for webinars.</td><td>Chunk audio and transcribe spoken content into captions displayed during the event.</td></tr><tr><td>Market research</td><td>A research firm analyzes customer feedback from interviews and focus groups.</td><td>Convert recordings into speaker-separated text, enabling easier analysis and insights extraction.</td></tr><tr><td>Multilingual content operations</td><td>A global team processes recordings in many languages without knowing the language in advance.</td><td>Rely on automatic language identification to route and transcribe each file across 65 supported languages.</td></tr></table>

## Pricing

\$0.10 per hour of audio.

## Technical specs

### Input formats

WAV, MP3, FLAC

Max file size: 300 MB / 2 hours.

### Supported languages

65 languages:

Afrikaans, Arabic, Armenian, Assamese, Azerbaijani, Bengali, Bosnian, Bulgarian, Burmese, Cantonese, Catalan, Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Filipino, Finnish, French, Galician, German, Greek, Gujarati, Hebrew, Hindi, Hungarian, Icelandic, Indonesian, Italian, Japanese, Javanese, Kannada, Kazakh, Korean, Latvian, Lithuanian, Macedonian, Malay, Malayalam, Marathi, Nepali, Norwegian Bokmål, Odia, Persian (Farsi), Polish, Portuguese, Punjabi, Romanian, Russian, Serbian, Slovak, Slovenian, Spanish, Swahili, Swedish, Tamil, Telugu, Thai, Turkish, Ukrainian, Urdu, Vietnamese, Welsh.

### Model architecture

Autoregressive speech-to-text model.

### Sample JSON response

```json
{
    "durationMilliseconds": 4000,
    "combinedPhrases": [
    { "text": "Gotcha.\nThat makes sense.\nDifferent classification.\nYeah, they they kind of..." }
    ],
    "phrases": [
    { "speaker": 0, "offsetMilliseconds": 80, "durationMilliseconds": 339,
    "text": "Gotcha.", "locale": "en", "confidence": 0 },
    { "speaker": 1, "offsetMilliseconds": 800, "durationMilliseconds": 460,
    "text": "That makes sense.", "locale": "en", "confidence": 0 },
    { "speaker": 0, "offsetMilliseconds": 1360, "durationMilliseconds": 860,
    "text": "Different classification.", "locale": "en", "confidence": 0 },
    { "speaker": 1, "offsetMilliseconds": 2320, "durationMilliseconds": 1200,
    "text": "Yeah, they they kind of...", "locale": "en", "confidence": 0 }
    ]
}
```

## Supported Azure regions

MAI-Transcribe-2.5 is available in the following Azure regions:

- Central India

- North Europe

- West Europe

- Central US

- Southeast Asia

- West US

- East US

- Sweden Central

- West US 2

## Distribution

You can call the model in one of two ways, depending on your preferred setup:

- Azure Speech SDK: access MAI-Transcribe-2.5 through the Azure Speech SDK.

- REST API: use the REST API directly to access the Speech service. For an example, see LLM Speech.

## More information

Learn more in the full Azure Speech Service documentation.
