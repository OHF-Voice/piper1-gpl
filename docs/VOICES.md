# 🗣️ Voices

[Listen to voice samples](https://rhasspy.github.io/piper-samples)

[Download voices](https://huggingface.co/rhasspy/piper-voices/tree/main)

Supported languages:

* Afrikaans, South Africa (Afrikaans, af_ZA)
* <span dir="rtl">العربية</span>, Jordan (Arabic, ar_JO)
* български, Bulgaria (Bulgarian, bg_BG)
* বাংলা, Bangladesh (Bengali, bn_BD)
* Català, Spain (Catalan, ca_ES)
* Čeština, Czech Republic (Czech, cs_CZ)
* Cymraeg, Great Britain (Welsh, cy_GB)
* Dansk, Denmark (Danish, da_DK)
* Deutsch, Germany (German, de_DE)
* Ελληνικά, Greece (Greek, el_GR)
* English, Great Britain (English, en_GB)
* English, United States (English, en_US)
* Español, Argentina (Spanish, es_AR)
* Español, Spain (Spanish, es_ES)
* Español, Mexico (Spanish, es_MX)
* eesti, Estonia (Estonian, et_EE)
* Euskara, Spain (Basque, eu_ES)
* <span dir="rtl">فارسی</span>, Iran (Farsi, fa_IR)
* Suomi, Finland (Finnish, fi_FI)
* Français, France (French, fr_FR)
* ગુજરાતી, India (Gujarati, gu_IN)
* <span dir="rtl">עברית</span>, Israel (Hebrew, he_IL)
* हिंदी, India (Hindi, hi_IN)
* Magyar, Hungary (Hungarian, hu_HU)
* հայերեն, Armenia (Armenian, hy_AM)
* Bahasa Indonesia, Indonesia (Indonesian, id_ID)
* íslenska, Iceland (Icelandic, is_IS)
* Italiano, Italy (Italian, it_IT)
* 日本語, Japan (Japanese, ja_JP)
* ქართული ენა, Georgia (Georgian, ka_GE)
* қазақша, Kazakhstan (Kazakh, kk_KZ)
* ಕನ್ನಡ, India (Kannada, kn_IN)
* 한국어, South Korea (Korean, ko_KR)
* Kurmancî, Turkey (Kurmanji Kurdish, ku_TR)
* Lëtzebuergesch, Luxembourg (Luxembourgish, lb_LU)
* Lietuvių, Lithuania (Lithuanian, lt_LT)
* Latviešu, Latvia (Latvian, lv_LV)
* മലയാളം, India (Malayalam, ml_IN)
* मराठी, India (Marathi, mr_IN)
* नेपाली, Nepal (Nepali, ne_NP)
* Nederlands, Belgium (Dutch, nl_BE)
* Nederlands, Netherlands (Dutch, nl_NL)
* Norsk, Norway (Norwegian, no_NO)
* Polski, Poland (Polish, pl_PL)
* Português, Brazil (Portuguese, pt_BR)
* Português, Portugal (Portuguese, pt_PT)
* Română, Romania (Romanian, ro_RO)
* Русский, Russia (Russian, ru_RU)
* සිංහල, Sri Lanka (Sinhala, si_LK)
* Slovenčina, Slovakia (Slovak, sk_SK)
* Slovenščina, Slovenia (Slovenian, sl_SI)
* shqip, Albania (Albanian, sq_AL)
* srpski, Serbia (Serbian, sr_RS)
* Svenska, Sweden (Swedish, sv_SE)
* Kiswahili, Democratic Republic of the Congo (Swahili, sw_CD)
* தமிழ், India (Tamil, ta_IN)
* తెలుగు, India (Telugu, te_IN)
* ไทย, Thailand (Thai, th_TH)
* Türkçe, Turkey (Turkish, tr_TR)
* украї́нська мо́ва, Ukraine (Ukrainian, uk_UA)
* <span dir="rtl">اردو</span>, Pakistan (Urdu, ur_PK)
* Oʻzbekcha, Uzbekistan (Uzbek, uz_UZ)
* Tiếng Việt, Vietnam (Vietnamese, vi_VN)
* 简体中文, China (Chinese, zh_CN)

## Models

Voices are trained with [VITS](https://github.com/jaywalnut310/vits/) and exported to the [onnxruntime](https://onnxruntime.ai/).
You will need two files per voice:

1. A `.onnx` model file, such as [`en_US-lessac-medium.onnx`](https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx)
2. A `.onnx.json` config file, such as [`en_US-lessac-medium.onnx.json`](https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json)

The `MODEL_CARD` file for each voice contains important licensing information. Piper is intended for personal use and text to speech research only; we do not impose any additional restrictions on voice models. Some voices may have restrictive licenses, however, so please review them carefully!

Some older voices have a smaller phoneme set (`num_symbols` is 130 in the config file) and skip any phoneme they don't know with a `Missing phoneme from id map` warning. These voices don't have the nasal vowel mark (U+0303), so words like "bon", "não" or "चाँद" lose their nasal vowel: `fr_FR-gilles-low`, `fr_FR-mls_1840-low`, `fr_FR-siwis-low`, `ne_NP-google-x_low`, `pl_PL-mls_6892-low`, and `pt_BR-edresson-low`. The other French, Nepali, Polish, and Portuguese voices have it. Only a retrained voice can fix this.
