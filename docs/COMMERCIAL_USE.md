# 💼 Commercial use

This page lists the Piper voices whose **entire training chain** uses recordings
whose licenses permit commercial use. It is a companion to
[Voice licensing](LICENSING.md); read that first. Everything said there still
applies:

* This is not legal advice, and nobody involved in Piper is a lawyer.
* The Piper project grants no license over voice models. A voice's rights come
  from its training data and from the person who trained it.
* Whether a trained model is a derivative work of its recordings is unsettled.
  **Piper takes no position on it.** This list only tells you which voices avoid
  restrictive datasets anywhere in their history, which is the question people
  usually mean when they ask "can I use this commercially?"

## How a voice gets on this list

A voice is listed when every dataset in its chain permits commercial use. The
chain is the voice's own dataset, plus the dataset of the voice it was
fine-tuned from, and so on back to a voice trained from scratch. Each one has
to be CC0, public domain, CC BY, CC BY-SA, Apache 2.0, or a custom license that
says commercial use is permitted.

Retraining does not change a voice's own dataset. For example,
`en_US-amy-medium` has been retrained away from lessac, but its recordings have
no documented license, so it is not listed. `en_US-hfc_female-medium` is
CC BY-NC-SA however it is trained.

## Check the copy you have

Many voices below were **retrained in late 2026** to remove a lessac base
from their chain. The voice name did not change. A copy downloaded before the
retrain is the old version and **does not qualify**, even though it has the
same file name.

The `MODEL_CARD` next to the voice says which version you have. For a voice in
the rdh or hifi_tts_92 tables, its `Training` section must name that base. If
it says "Finetuned from U.S. English lessac voice", download the voice again.

## Voices fine-tuned from rdh

[rdh][rdh] is a Flemish (nl_BE) male voice, trained from scratch on CC0
recordings. Apart from `ar_JO-clartts-medium`, `as_IN-rasa_male-medium`,
`bn_IN-rasa_male-medium`, `en_GB-northern_english_male-medium`,
`en_US-sam-medium`, `eu_ES-antton-medium`, `hi_IN-rasa_male-medium`,
`or_IN-rasa_male-medium` and `pt_BR-edresson-medium`, these voices' own
datasets are CC0 or public domain as well, so nothing in the chain asks
anything of you.

| Voice | Dataset license |
| ----- | --------------- |
| `nl_BE-rdh-medium` (the base itself) | CC0 |
| `ar_JO-clartts-medium` | CC BY 4.0 |
| `as_IN-rasa_male-medium` | CC BY 4.0. Needs Piper 1.9.3 or higher |
| `bg_BG-dimitar-medium` | CC0 |
| `bn_IN-rasa_male-medium` | CC BY 4.0. Needs Piper 1.9.3 or higher |
| `de_DE-thorsten-medium` | CC0 |
| `de_DE-thorsten_emotional-medium` | CC0. 8 emotions as speakers, fine-tuned from `de_DE-thorsten-medium` |
| `en_GB-northern_english_male-medium` | CC BY-SA 4.0 |
| `en_US-joe-medium` | CC0 |
| `en_US-mike-medium` | CC0 |
| `en_US-sam-medium` | Apache 2.0 |
| `es_ES-carlfm-medium` | Public domain (LibriVox readings). Replaces `es_ES-carlfm-x_low` |
| `es_ES-davefx-medium` | CC0 |
| `eu_ES-antton-medium` | CC BY 4.0, synthetic recordings ([see below](#synthetic-recordings)) |
| `fi_FI-harri-medium` | CC0 |
| `fr_FR-gilles-medium` | CC0. Replaces `fr_FR-gilles-low` |
| `hi_IN-rasa_male-medium` | CC BY 4.0 |
| `hu_HU-imre-medium` | CC0 |
| `ja_JP-kokoro-medium` | Public domain (LibriVox readings). Needs Piper 1.7.0 or higher |
| `ne_NP-chitwan-medium` | CC0 |
| `nl_BE-flemishguy-medium` | CC0 |
| `nl_NL-alex-medium` | CC0 |
| `nl_NL-pim-medium` | CC0 |
| `nl_NL-ronnie-medium` | CC0 |
| `no_NO-talesyntese-medium` | CC0 |
| `or_IN-rasa_male-medium` | CC BY 4.0. Needs Piper 1.9.3 or higher |
| `pl_PL-darkman-medium` | CC0 |
| `pl_PL-mc_speech-medium` | CC0 |
| `pt_BR-cadu-medium` | CC0 |
| `pt_BR-edresson-medium` | CC BY 4.0 |
| `pt_BR-jeff-medium` | CC0 |
| `ro_RO-mihai-medium` | CC0 |
| `ru_RU-denis-medium` | CC0 |

Only the `medium` quality of these voices is listed. Other qualities of the
same voices, such as `de_DE-thorsten-high` and `fi_FI-harri-low`, still descend
from lessac or ryan.

## Voices fine-tuned from hifi_tts_92

`en_US-hifi_tts_92-medium` is trained from scratch on reader 92 (Cori Samuel)
of the [Hi-Fi Multi-Speaker English TTS dataset][hifi-tts], which is
**CC BY 4.0**. Every voice in this group therefore carries an attribution
requirement for Hi-Fi TTS, in addition to whatever its own dataset asks for.

| Voice | Dataset license | Notes |
| ----- | --------------- | ----- |
| `en_US-hifi_tts_92-medium` (the base itself) | CC BY 4.0 | |
| `af_ZA-google-medium` | CC BY-SA 4.0 | 9 speakers |
| `as_IN-rasa_female-medium` | CC BY 4.0 | Needs Piper 1.9.3 or higher |
| `bn_BD-google-medium` | CC BY-SA 4.0, plus the [CMU Indic license][cmu] for speaker `rm` | 16 speakers. The CMU license asks you to keep its copyright notice, which is in the `MODEL_CARD` |
| `bn_IN-rasa_female-medium` | CC BY 4.0 | Needs Piper 1.9.3 or higher |
| `ca_ES-upc_ona-medium` | CC BY-SA 3.0 ES | `ca_ES-upc_ona-x_low` is trained from scratch |
| `cs_CZ-jirka-medium` | CC0 | `cs_CZ-jirka-low` still descends from lessac |
| `cy_GB-bu_tts-medium` | CC0 | 7 speakers |
| `de_DE-kerstin-medium` | CC0 | |
| `el_GR-rapunzelina-medium` | CC0 | `el_GR-rapunzelina-low` still descends from lessac |
| `en_GB-alba-medium` | CC BY 4.0 | |
| `en_GB-aru-medium` | CC BY 4.0 | 12 speakers |
| `en_GB-cori-medium` | CC BY 4.0 | Same reader and dataset as the base |
| `en_GB-jenny_dioco-medium` | [Custom][jenny] | Commercial use permitted; the voice must be called "Jenny", and "Jenny (Dioco)" where practical |
| `en_GB-southern_english_female-medium` | CC BY-SA 4.0 | 28 speakers. New quality; `en_GB-southern_english_female-low` still descends from ryan |
| `en_GB-vctk-medium` | CC BY 4.0 | 109 speakers |
| `en_US-kathleen-medium` | CC0 | New quality; `en_US-kathleen-low` still descends from ryan |
| `es_ES-sharvard-medium` | CC BY 3.0 | |
| `et_EE-news-medium` | CC BY | 4 speakers |
| `eu_ES-maider-medium` | CC BY 4.0 | Synthetic recordings ([see below](#synthetic-recordings)) |
| `fr_FR-siwis-medium` | CC BY 4.0 | |
| `fr_FR-upmc-medium` | CC BY-SA 4.0 | 2 speakers |
| `gu_IN-google-medium` | CC BY-SA 4.0 | 35 speakers |
| `hi_IN-rasa_female-medium` | CC BY 4.0 | |
| `hu_HU-anna-medium` | CC0 | |
| `hu_HU-berta-medium` | CC0 | |
| `is_IS-talromur-medium` | CC BY 4.0 | 4 speakers |
| `it_IT-paola-medium` | CC0 | Retrained on a different recording set than the earlier paola |
| `kn_IN-google-medium` | CC BY-SA 4.0 | 45 speakers |
| `ml_IN-google-medium` | CC BY-SA 4.0 | 38 speakers |
| `mr_IN-google-medium` | CC BY-SA 4.0 | 9 speakers |
| `ne_NP-google-medium` | CC BY-SA 4.0 | 18 speakers; `ne_NP-google-x_low` is trained from scratch |
| `nl_BE-nathalie-medium` | CC0 | |
| `or_IN-rasa_female-medium` | CC BY 4.0 | Needs Piper 1.9.3 or higher |
| `pl_PL-gosia-medium` | CC0 | |
| `pt_BR-faber-medium` | CC0 | |
| `pt_PT-tugão-medium` | CC0 | |
| `ru_RU-dmitri-medium` | CC0 | |
| `ru_RU-natasha-medium` | CC BY 4.0 | |
| `si_LK-google-medium` | CC BY-SA 4.0 | 11 speakers |
| `sk_SK-lili-medium` | CC0 | |
| `st_ZA-google-medium` | CC BY-SA 4.0 | 4 speakers; needs Piper 1.9.0 or higher |
| `ta_IN-google-medium` | CC BY-SA 4.0 | 40 speakers |
| `te_IN-google-medium` | CC BY-SA 4.0 | 39 speakers |
| `tn_ZA-google-medium` | CC BY-SA 4.0 | 4 speakers; needs Piper 1.9.0 or higher |
| `tt_RU-issai_female-medium` | CC BY 4.0 | |
| `uk_UA-lada-medium` | Apache 2.0 | New quality; `uk_UA-lada-x_low` is trained from scratch |
| `vi_VN-vais1000-medium` | CC BY 4.0 | |
| `xh_ZA-google-medium` | CC BY-SA 4.0 | 7 speakers; needs Piper 1.9.0 or higher |
| `zh_CN-chaowen-medium` | CC0 | |

## Synthetic recordings

`eu_ES-antton-medium` and `eu_ES-maider-medium` are trained on synthetic
speech, not on recordings of a person. Itzune generated about 100,000 clips
for each voice with the Antton and Maider TTS models from [HiTZ (Aholab)][hitz],
and released them as the [antton][itzune-antton] and [maider][itzune-maider]
datasets under CC BY 4.0. HiTZ releases those models under Apache 2.0 and
credits the voice recordings behind them as CC BY 4.0. Every license in that
chain permits commercial use. Credit Itzune's dataset, which is the URL on the
`MODEL_CARD`, and HiTZ.

## Voices trained from scratch

These voices have no base model, so only their own dataset matters.

| Voice | Dataset license |
| ----- | --------------- |
| `ca_ES-upc_ona-x_low` | CC BY-SA 3.0 ES |
| `ca_ES-upc_pau-x_low` | CC BY-SA 3.0 ES |
| `de_DE-mls-medium` | CC BY 4.0 |
| `en_GB-cori-high` | Public domain |
| `en_US-john-medium` | Public domain (fine-tuned from `en_US-kristin-medium`) |
| `en_US-kristin-medium` | Public domain |
| `en_US-libritts-high` | CC BY 4.0 |
| `en_US-ljspeech-high` | Public domain |
| `en_US-ljspeech-medium` | Public domain |
| `en_US-norman-medium` | Public domain |
| `fr_FR-mls-medium` | CC BY 4.0 |
| `it_IT-serena-high` | CC BY 4.0 |
| `it_IT-serena-medium` | CC BY 4.0 |
| `kk_KZ-iseke-x_low` | CC BY 4.0 |
| `kk_KZ-issai-high` | CC BY 4.0 |
| `kk_KZ-raya-x_low` | CC BY 4.0 |
| `ne_NP-google-x_low` | CC BY-SA 4.0 |
| `nl_BE-nathalie-x_low` | CC0 |
| `nl_BE-rdh-x_low` | CC0 |
| `nl_NL-mls-medium` | CC BY 4.0 |
| `no_NO-nvcc-medium` | CC0 |
| `sv_SE-nst-medium` | CC0 |
| `uk_UA-lada-x_low` | Apache 2.0 |
| `uk_UA-ukrainian_tts-medium` | CC0 |

The English public-domain voices were trained by Bryce Beattie; their training
notes are on [his site][bryce].

## What the licenses ask of you

| License | What it asks |
| ------- | ------------ |
| CC0, public domain | Nothing. |
| CC BY | Credit the dataset (and, for the hifi_tts_92 group, the base's dataset too). The `MODEL_CARD` has the dataset URL to cite. |
| CC BY-SA | Credit, and anything you build from the dataset is shared under the same license. Whether that reaches a trained model, or audio it produces, is one of the open questions above. |
| Apache 2.0 | Keep the license and any notice with what you distribute. |
| CMU Indic | Keep CMU's copyright notice and conditions with what you distribute, and do not use the authors' names to endorse your product. |

When you ship a voice, ship its `MODEL_CARD` with it. It is the only place the
licensing information lives (see [Voice licensing](LICENSING.md)).

## Not on this list

* **Everything fine-tuned from lessac or ryan.** That includes
  `en_US-libritts_r-medium` and `es_AR-daniela-high`, and, through an
  intermediate voice, `fa_IR-ganji` and `fa_IR-ganji_adabi` (from amir),
  `lt_LT-reginute1` and `lt_LT-ingute` (from irina), and `sv_SE-lisa` (from
  the earlier talesyntese).
  These voices are being retrained over time.
* **Non-commercial datasets**, whatever the base. Examples are hfc_female,
  hfc_male, ryan, semaine, l2arctic, saspeech, kss, hi_fi_captain, tsync2,
  lanfrica and xiao_ya.
* **Datasets with no documented license**, such as amy, irina and huayan.
  `en_US-danny-medium` is in this group: it is now fine-tuned from rdh, but
  its Mycroft recordings point to the Mimic 3 voices repository and state no
  license.
  `fa_IR-magnoliasis` is in this group: its Kaggle dataset lists no license
  and does not say who the speaker is or where the recordings came from.
  `en_US-arctic-medium` is in this group too, although it is now fine-tuned
  from hifi_tts_92. Its seven original CMU ARCTIC speakers (awb, bdl, clb,
  jmk, ksp, rms, slt) are under CMU's license, which permits commercial use,
  but the other eleven speakers were released with no license statement.
* **Datasets whose uploader may not hold the rights.** `es_MX-ald-medium` is now
  fine-tuned from rdh, and its dataset is labeled Unlicense. But the recordings
  look like vlog audio, and the dataset does not say whether the uploader is
  the speaker or has the speaker's permission. `fa_IR-amir-medium`, also now
  fine-tuned from rdh, is the same case: Datacula labels its dataset CC0 on its
  site and Apache 2.0 on Hugging Face, but the recordings are Amir Sooakhsh's
  voice from the Rokh podcast, and the dataset does not say that the podcast
  or the speaker agreed to the release.
* **Datasets that reserve all rights.** `en_GB-alan-medium` is now fine-tuned
  from rdh, but its recordings come from the Mimic 3 `apope` voice, whose
  license file reads "Copyright 2022 Mycroft AI, All Rights Reserved".
* **Licenses that restrict your customers.** The IIT Madras Indic TTS license
  covers `hi_IN-rohan-medium` and `ml_IN-arjun-medium` (both now fine-tuned
  from rdh), as well as `ml_IN-meera-medium` and `te_IN-maya-medium`. It is
  royalty-free and lets you own and sell what you build from the data, but
  whoever you sell it to may not resell, sublicense or reverse-engineer it,
  and you must keep IIT Madras's copyright notice. Because that limits what
  your customers can do, these voices are not listed.
* **Permissively licensed voices whose base is not documented.** Their own
  datasets allow commercial use, but their cards do not say whether they were
  trained from scratch. Ask the person who trained them:
  `cs_CZ-kasandra-medium`, `en_US-bryce-medium`, `es_MX-claude-high`,
  `lv_LV-aivars-medium`, `sl_SI-artur-medium`, `te_IN-padmavathi-medium`,
  `te_IN-venkatesh-medium`, `uk_UA-mykyta-high`, `uk_UA-oleksa-high` and
  `uk_UA-tetiana-high`.
* **Voices whose card only says "See URL".** These have not been reviewed yet.
  Follow the link on the card and walk the chain yourself.

<!-- Links -->
[rdh]: https://github.com/r-dh/dutch-vl-tts
[hifi-tts]: https://www.openslr.org/109/
[jenny]: https://github.com/dioco-group/jenny-tts-dataset
[cmu]: http://festvox.org/cmu_indic/index.html
[bryce]: https://brycebeattie.com/files/tts/
[hitz]: https://huggingface.co/HiTZ/TTS-eu_antton
[itzune-antton]: https://huggingface.co/datasets/itzune/antton-dataset
[itzune-maider]: https://huggingface.co/datasets/itzune/maider-dataset
