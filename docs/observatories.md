# Observatories and archives

Which telescopes have images or detections we can use, whether they still observe, what they cover, and how to get the data.

**Status was checked online on 24 December 2026.** "Tested" means a small public query, mostly on the COSMOS field, returned rows that day. It does not mean a download was tried. Counts and dates without a link come from those queries. When you recheck an archive, change its date here.

**Before you query or download:** follow the [project rules](../AGENTS.md). E2 is sealed, so never query it. Look on this Mac and in the Drive manifests first. Downloads need a yes. Query archives by wide sky boxes and match object positions locally.

## Overview

| Data | Observing now? | Sky | Single-exposure depth | Public? | Archive on 24 December | We have used it for |
|---|---|---|---|---|---|---|
| [DECam](#decam-blanco-4-m-chile) | Yes | Mostly south, some north | about 23.1 (median listed) | Yes, usually after 12 months | Tested, works | Main search, follow-up |
| [Rubin](#rubin-84-m-chile) | Yes | South and ecliptic | about 24.5 | Alerts yes, images no | Alerts tested, work | Linking alerts |
| [Subaru HSC](#subaru-hyper-suprime-cam-82-m-hawaii) | Not checked | Selected fields | 24.3–26.0 by band | Yes, with free accounts | Sites answer | Deep search, recovering objects |
| [VST](#vst-omegacam-26-m-chile) | Yes | South, selected fields | r 23.8–24.2 in 320 s (measured) | Yes, after 12 months | Tested, reduced service until 3 January | Recovering objects |
| [CFHT](#cfht-megacam-36-m-hawaii) | Yes | North and equator | 24.1–25.2 (OSSOS) | Yes, after 12 months | Works, slow | Recovering objects |
| [Pan-STARRS1](#pan-starrs1-18-m-hawaii) | Survey ended 2014 | Dec > −30° | about 22 | Yes | Tested, works | Trial on known objects |
| [ZTF](#ztf-12-m-california) | Yes, phase ends 31 December 2026 | North | about 20.5 | Yes, after 60 days | Tested, works | Coverage estimate only |
| [Euclid](#euclid-12-m-space) | Yes | 1,900 deg² plus deep fields | I_E about 26.2 | Yes | Tested, works | Listings only |
| [SkyMapper](#skymapper-13-m-australia) | Survey ended | South, 26,000 deg² | Not checked | Yes | Tested, works | Nothing yet |
| [WISE / NEOWISE](#infrared-surveys-wise-iras-akari) | Ended 2024 | Whole sky, infrared | W1 about 16.7 (search limit) | Yes | Tested, works | Nothing yet |
| [IRAS / AKARI](#infrared-surveys-wise-iras-akari) | Ended | Whole sky, far infrared | — | Yes | AKARI page answers | Two published candidates |

Depths are 5σ magnitudes from [our band comparison](hsc-deep-plan.md#other-public-data-in-the-band-16-december-2026) unless a section says otherwise. They mix filters and definitions, so use them to rank surveys, not to plan a detection.

For every other archive the MPC accepts, see the [sorted list with MPC codes](#every-archive-on-the-mpcs-list-sorted-by-use-for-tnos).

**Which to try first for a new object:**
1. **DECam:** most sky, most nights, and single CCDs can be fetched.
2. **VST and Subaru HSC:** as deep or deeper, where they happen to cover the path.
3. **CFHT:** also deep, and single detectors can be fetched, but its archive search is slow.
4. **Pan-STARRS1 and ZTF:** only for objects brighter than about 22 and 20.5.

## DECam (Blanco 4 m, Chile)

**Status:** observing. The archive holds 4,689 raw files dated 1–24 December 2026.

**Coverage**
- 859,251 archive records for 2012–2023, about 3 deg² each ([how counted](hsc-deep-plan.md#other-public-data-in-the-band-16-december-2026)).
- [Seasons per DES field](seasons.md) and [expected stacked depth by field](hsc-deep-plan.md#expected-decam-search-depth-field-by-field-16-december-2026).

| Part | What it is |
|---|---|
| DES deep fields (C, E, S, X) | Repeated visits 2013–2018, our main search. E2 is sealed |
| DES wide survey | [5,200 deg²](https://noirlab.edu/science/data-services/surveys), 2013–2018 |
| Other public programmes | Everything else in the archive, after the proprietary period |
| [DELVE DR3](https://datalab.noirlab.edu/data/delve) | Stacked images and catalogues, about 20,000 deg² in griz |
| [Legacy Surveys DR11](https://www.legacysurvey.org/dr11/description/) | Stacked images and catalogues over 20,000 deg², DECam data to September 2024. Good for spotting fixed sources |

**Access**
- **Archive:** [NOIRLab Astro Data Archive](https://astroarchive.noirlab.edu/), no login for public files. The API is at `/api/adv_search/find/`. Limit queries by sky box or date: a count over all DECam images timed out.
- **Downloads:** use [`cross_archive.fetch`](../scripts/README.md#download-decam-images). Above 1 GB it uses the Modal worker. See [data.md](data.md) for storage and [Colab fetches](data.md#new-fields-straight-to-drive-with-colab).
- **Catalogues:** [Astro Data Lab](https://datalab.noirlab.edu/), free account for full access.
- **Trap:** one exposure can be listed several times under different processing versions, so image counts are not exposure counts. Prefer `v1`/`vx` over `ls9`/`ls10`.

## Rubin (8.4 m, Chile)

**Status:** observing. Fink's newest night is 22 December 2026, with 167,239 alerts. A [Rubin planning paper](https://rtn-115.lsst.io/) puts the formal survey start at 29 June 2026.

| Part | Contents | Who can use it |
|---|---|---|
| Alerts | Detections on difference images, since [February 2026](https://rubinobservatory.org/for-scientists/resources/early-science). Fink's records start on 25 October 2025 | Everyone |
| [Data Preview 1](https://dp1.lsst.io/) | Seven fields of about 1 deg², late 2024 | Data-rights holders |
| [Data Preview 2](https://dp2.lsst.io/) | April 2025 to January 2026. Single exposures over about 15,000 deg², stacks over about 3,000. Released in full on 15 December 2026 | Data-rights holders |
| Data Release 1 | Expected [about two years after the survey start](https://rubinobservatory.org/for-scientists/resources/early-science) | Data-rights holders |

Rubin gives data rights to scientists and students in the US and Chile, and to named members of international teams. Our docs do not record an account.

**Access to alerts**
- **Fink:** the [REST API](https://doc.lsst.fink-broker.org/services/api/conesearch/) needs no login and suits small regions. [Data Transfer](https://doc.lsst.fink-broker.org/services/data_transfer/) needs registration and suits bulk exports. See [our notes on both](rubin.md#public-rubin-alerts-for-a-distant-object-search-14-december-2026).
- **Already local:** all 18,100,401 alerts from 25 October 2025 to 17 December 2026, in 2.6 GB ([details](rubin.md#wide-export-17-december-2026)). New exports need a yes.
- **Other brokers:** [Lasair](https://lasair.lsst.ac.uk/) and [ALeRCE](https://alerce.online/) both answer. We have not used them.
- **Scripts:** [Rubin section of the script guide](../scripts/README.md#rubin-alerts-rubin-a-feasibility-question-still-open).

**Limits:** a missing alert does not prove an empty place, because alerts need a template image. Others search the same alerts within days, so compare with Skydex early.

## Subaru Hyper Suprime-Cam (8.2 m, Hawaii)

**Status:** the two processed-data sites answer. For the raw archive, SMOKA, the sources conflict:
- NAOJ's [data centre](https://www.adc.nao.ac.jp/E/) reported on 1 December that SMOKA was suspended for security reasons. That is from a search result, because the site blocks automated requests from here. Do not script requests to it.
- [SMOKA itself](https://smoka.nao.ac.jp/) answered on 24 December, with notices from the same day and a working search form. It refused connections from this Mac on 15 December.
- No search or data request was tried, so test one before relying on it. Replies are slow from 29 December to 3 January.

Whether the camera is observing now was not checked.

| Part | Coverage | Archive |
|---|---|---|
| [HSC-SSP](https://hsc-release.mtk.nao.ac.jp/doc/), release 3 (August 2021) | Over 600 deg² in Wide, Deep and UltraDeep layers. Release 4 has no date | Free account |
| [HSC Legacy Archive 2020](https://hscla.mtk.nao.ac.jp/doc/) (April 2026) | About 7,500 deg² in at least one filter, other programmes through 2020. Leaves out HSC-SSP | Separate free account |
| Raw images | Public after [18 months](https://arxiv.org/html/2101.05463) | [SMOKA](https://smoka.nao.ac.jp/), registration needed |

**Our coverage notes:** [HSC over the DES fields](surveys.md#subaru-hsc-coverage-of-our-fields-15-december-2026) and [which SSP fields are near the ecliptic](hsc-deep-plan.md#which-ssp-deep-fields-are-in-the-band).

**Access:** [`ssp_query.py`](../scripts/planet_x2/ssp_query.py) runs SQL with `--site ssp` or `--site la`, reading the accounts from the macOS Keychain. [`ssp_fetch.py`](../scripts/planet_x2/ssp_fetch.py) downloads calibrated images. Source lists are about 70 times smaller than images, so start with them.

**Used for:** the [DEEP2-3 search](hsc-deep2-3-search-plan.md), the 2016 images that [confirmed the 41 AU object](rubin.md#links-at-4080-au-against-the-mpc-catalogue-23-december-2026), and a [stopped search for Planet X2](hsc-deep-plan.md).

## VST OmegaCAM (2.6 m, Chile)

**Status:** observing. The newest science exposure listed is from 24 December 2026, 08:27 UTC. The [ESO archive](https://archive.eso.org/cms.html) warns of technical problems and reduced service from 24 December to 3 January. Our queries worked, but a broad one took 45 s.

**Coverage:** about 1 deg² per exposure, 484,753 science files since April 2011. The 5σ depth of r 23.8–24.2 comes from the 320 s exposures of the COSMOS object below, on three nights.

| Part | Coverage |
|---|---|
| [KiDS release 5](https://kids.strw.leidenuniv.nl/DR5/index.php) | 1,347 deg² in ugri, two passes in i. Too few dates to link objects by itself |
| VOICE | C fields, and E1's area in u only ([notes](surveys.md#public-data-with-the-strongest-single-night-signal-15-december-2026)) |
| Other programmes | Single fields with many nights, such as those used below |
| VST ATLAS | Wide southern survey, not looked into |

**Access**
- **Search:** ESO's TAP service, `https://archive.eso.org/tap_obs/sync`, table `dbo.raw` with `instrument='OMEGACAM'` and `dp_cat='SCIENCE'`. No login.
- **Download:** `https://dataportal.eso.org/dataPortal/file/<dp_id>`. No login for public files. We ran six at a time.
- **Size:** about 220–270 MB per exposure. Files come whole, so we keep only the CCDs needed and compare every pixel before deleting the original.
- **Local scripts:** `vst.py` (search), `vst_get.py` (download with a size cap) and `vst_trim.py` in `data/rubin/eb130/`.

**Used for recovering closer objects:**

| Object | VST images | Result |
|---|---|---|
| [2026 EB130](rubin.md#precovery-of-2026-eb130-24-december-2026), about 41 AU | 50 exposures in g and r, 2023–2024 | The first 15 alone found nothing. All 50 with DECam gave the orbit that predicted the 2013, 2016 and 2021 images |
| [41 AU object in COSMOS](rubin.md#links-at-4080-au-against-the-mpc-catalogue-23-december-2026) | 20 r exposures, five nights, 2020–2022 | Found where predicted. Orbit errors shrank three to four times |
| [DEEP2-3 object with a stretched orbit](hsc-deep2-3-search-plan.md#pilot-results) | Ten i exposures, 29 November and 3 December 2020 | Found, later confirmed by DECam images of 2017–2018 |

**Lesson:** list every year and band at the start. The first EB130 list held only r images from 2024 and missed the 2023 nights that mattered.

## CFHT MegaCam (3.6 m, Hawaii)

**Status:** observing. The newest frames found in the archive are from 11 December 2026, and [calls for 2027 are out](https://www.cfht.hawaii.edu/en/news/).

**Coverage:** [about 1 deg² per exposure](https://www.cfht.hawaii.edu/Instruments/Imaging/Megacam/).

| Part | Coverage |
|---|---|
| OSSOS | 164 deg² near the ecliptic in eight blocks, limits 24.1–25.2 ([notes](hsc-deep-plan.md#published-searches-that-could-exclude-part-of-planet-x2s-sky-16-december-2026)). Made for Kuiper-belt objects |
| [UNIONS / CFIS](https://iopscience.iop.org/article/10.3847/1538-3881/ae03ab) | Northern sky in u and r, thousands of deg². Two public releases are planned; no date found |
| CFHT Legacy Survey | Older wide and deep fields, not looked into. Its public pages at CFHT and CADC gave error 404 |
| Other programmes | Public after [one year](https://www.cfht.hawaii.edu/Instruments/Imaging/Megacam/) |

**Access**
- **Search:** the [Canadian Astronomy Data Centre](https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/en/), TAP service `https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync`. No login for public records.
- **Keep queries narrow.** A date-limited one took 6 s. Queries by image footprint, and counts, timed out here and in the EB130 work. What worked there was asking for target positions in date slices (`others_cfht.py`, local).
- **Moving objects:** its SSOIS tool finds images along an orbit, for many telescopes. It receives the object's positions, so use it only for published objects.
- **Download single detectors.** The files are at `https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/<id>p.fits.fz` and accept byte ranges. One detector is about 9 MB, a whole file about 300 MB. Local example: `layout.py` in `data/planet_x2/hsc/deep23/elsewhere/cfht2015/`.
- **Header positions can be off** by up to 13 pixels towards the end of a detector. Refit them to catalogue stars.

**Used for:**

| Object | CFHT images | Result |
|---|---|---|
| [First DEEP2-3 object](hsc-deep2-3-search-plan.md#pilot-results) | Six detectors, 10 and 11 September 2015 | Found where predicted. Its sightings now span 6.1 years |
| 2020 MK53 | Eight exposures of 1–2 June 2019, plus others to learn the camera pattern | Not found. Half of the artificial objects were recovered at gri 26.0 (local report in `work/mk53-stars/cfht_deep/`) |
| [2026 EB130](rubin.md#precovery-of-2026-eb130-24-december-2026) | Listings only | Three r exposures of 25 February 2015 are a good match, expected S/N about 8, not downloaded. The 912 MB in our notes is for whole files |
| 41 AU object in COSMOS | Listings only | No exposure on its path. The nearest MegaCam field was 1.07° away |

**Trap:** CADC also lists Subaru HSC, but only to April 2016.

## Pan-STARRS1 (1.8 m, Hawaii)

**Status:** the public survey is finished. COSMOS has 121 single-epoch images from December 2009 to December 2014. The telescopes now mostly [hunt near-Earth objects](https://www2.ifa.hawaii.edu/research/Pan-STARRS.shtml); we found no public archive of those images.

**Coverage:** the sky north of Dec −30° in g, r, i, z and y.

| Part | Use |
|---|---|
| Single-epoch images ("warps") | Older positions of brighter objects |
| Stacked images and catalogue | Fixed sources, brightness calibration |

**Access:** [MAST](https://outerspace.stsci.edu/display/PANSTARRS/), no login. List images with `https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra=…&dec=…&type=warp`, then request cutouts. That sends the position to MAST, so use it only for published objects.

**Used for:** [a trial on 11 known objects](rubin.md#pan-starrs-single-exposure-rehearsal-14-december-2026).

## ZTF (1.2 m, California)

**Status:** observing. The current phase [ends on 31 December 2026](https://www.ztf.caltech.edu/ztf-public-releases.html), and we found no official word on what follows. The latest release is DR24 (January 2026); DR25 is due on 20 January 2027.

**Coverage:** the northern sky, [25,000–30,000 deg²](https://irsa.ipac.caltech.edu/Missions/ztf.html), since March 2018.

| Part | When public |
|---|---|
| Public survey images in g and r | After 60 days. The newest COSMOS image was exactly that old |
| Partner and Caltech images | After about 18 months |
| Alerts | At once, through brokers |

**Access:** [IRSA](https://irsa.ipac.caltech.edu/Missions/ztf.html), no login, by web page or image API. It also has a moving-object search.

**Used for:** [coverage estimates](hsc-deep-plan.md#other-public-data-in-the-band-16-december-2026). At about 20.5 it is too shallow for most of our objects.

## Euclid (1.2 m, space)

**Status:** the survey is running. [Data Release 1](https://www.cosmos.esa.int/web/euclid/dr1-timeline) came out on 12 November 2026, with more products expected in mid-2027.

**Coverage:** about 1,900 deg² of the wide survey, plus the deep fields.

Records at the centre of each field (one point, not the whole field):

| Field | Euclid images | Dates |
|---|---|---|
| Deep Field Fornax | Yes, 36 visible-light stacked frames | August 2024 to January 2025 |
| C3 | Yes, mostly mosaics without dates | — |
| COSMOS | Yes, 86 visible-light stacked frames | November 2023 to November 2024 |
| E1, S2, X3 | None | — |

This answers the E1 question left open in [surveys.md](surveys.md#public-data-with-the-strongest-single-night-signal-15-december-2026), at least for its centre.

**Access:** [IRSA](https://irsa.ipac.caltech.edu/euclid-archive-documentation/), no login for our query, or the [ESA archive](https://eas.esac.esa.int/sas/). IRSA's image search is `https://irsa.ipac.caltech.edu/SIA` with `FACILITY=Euclid`. To find moving objects, use dated frames, not mosaics.

**Used for:** listings only. The spacecraft is far from Earth, so predict positions as seen from Euclid.

## SkyMapper (1.3 m, Australia)

**Status:** the survey ran [from 2014 to 2023](https://cga.anu.edu.au/research/facilities/skymapper). Whether the telescope still observes was not confirmed.

**Coverage:** [release 4](https://skymapper.anu.edu.au/) has over 400,000 images of 26,000 deg² in the south, taken from 2014 to 2021.

**Access:** no login, but the website can take over 30 s to load. Our image query returned 74 images of COSMOS from 2018 to 2021. The service is `https://api.skymapper.nci.org.au/public/siap/dr4/query`.

**Used for:** nothing yet. It could help with bright southern objects. A [recent paper](https://iopscience.iop.org/article/10.3847/2515-5172/aec560) used it to find a dwarf-planet candidate in older images.

## Infrared surveys: WISE, IRAS, AKARI

All have ended. They matter only for large, distant planets.

| Survey | Dates | Access | Our use |
|---|---|---|---|
| WISE / NEOWISE | 2009–2011 and 2013–[August 2024](https://irsa.ipac.caltech.edu/Missions/wise.html) | [IRSA](https://irsa.ipac.caltech.edu/Missions/wise.html), no login, final release November 2024 | [Published limits](hsc-deep-plan.md#published-searches-that-could-exclude-part-of-planet-x2s-sky-16-december-2026) only |
| IRAS | 1983 | [IRSA](https://irsa.ipac.caltech.edu/frontpage/) | [Candidate check](precovery-iras-akari-plan.md) |
| AKARI | 2006–2007 all-sky survey | [JAXA](https://www.ir.isas.jaxa.jp/AKARI/Archive/) | [Candidate check](precovery-iras-akari-plan.md), [two vanished sources](precovery-akari-single-plan.md) |

## Other telescopes

| Telescope | Status and access | Worth it for us? |
|---|---|---|
| Hubble, JWST | Observing. [MAST](https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html) | Tiny fields. Listings checked for both closer objects, no match |
| Gemini | [Archive](https://archive.gemini.edu/) refuses anonymous use from our network and asks for a login | Small fields |
| Keck | Keck archive. Listings of three instruments (LRIS, DEIMOS, ESI) checked for the 41 AU object | Small fields, nothing within 12′ |
| Roman | [Launched 30 August 2026](https://www.stsci.edu/roman), still being commissioned. Data go to MAST with [no proprietary period](https://www.stsci.edu/contents/newsletters/2026-volume-43-issue-01/roman-delivering-data-that-unlocks-discovery) | One to watch in 2027. What MAST already holds was not checked |
| KMTNet | [KS4 release 1](https://datalab.noirlab.edu/data/ks4): about 4,000 deg² south of Dec −28.8°, 2019–2023, depth 22–23.5 | Possibly. Whether single exposures are public was not checked |
| ATLAS | Observing. [Forced photometry](https://fallingstar-data.com/forcedphot/) after registration | Too shallow for most of our objects |
| VISTA | Camera [retired in March 2023](https://ui.adsabs.harvard.edu/abs/2023Msngr.191...42E/abstract). [VISTA archive](http://vsa.roe.ac.uk/) and ESO | Near infrared. Not looked into |

## Every archive on the MPC's list, sorted by use for TNOs

The MPC lists [38 archives with their observatory codes](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-to-submit-archival-observations/). This sorts all of them by how much they help us find or track distant objects.

**How it was sorted:** "TNOs found" counts discovery sites in the MPC's [TNO list](https://www.minorplanetcenter.net/iau/lists/TNOs.html) of 4,156 objects on 24 December 2026. Centaurs and scattered-disc objects are on a [separate list](https://www.minorplanetcenter.net/iau/lists/Centaurs.html) and are not counted. The groups are our judgement from those counts, depth and field size. Depths marked C are from [CATCH](https://catch.astro.umd.edu/about), a search tool for several of these archives.

### Best for finding TNOs

| Archive | MPC codes | TNOs found | Notes |
|---|---|---:|---|
| Mauna Kea | 568, T09, T14 (also T10–T13, T16, T17) | 1,893 | Subaru is T09, [HSC section](#subaru-hyper-suprime-cam-82-m-hawaii). CFHT is T14, [CFHT section](#cfht-megacam-36-m-hawaii). 568 is a shared older code with 1,319 of these. T10–T13 are of no use here; T16 and T17 are Keck, with small fields |
| DECam | W84 | 683 | Our main source, [DECam section](#decam-blanco-4-m-chile) |
| Rubin | X05 | 234 | Alerts are public, images are not, [Rubin section](#rubin-84-m-chile) |
| New Horizons search | 266 (Subaru), 267 (CFHT) | 185 | All under 266. Very deep, but one small area of sky |
| VST | X11 | 0 | Recovered three of our closer objects, [VST section](#vst-omegacam-26-m-chile) |

### Useful for older positions

| Archive | MPC codes | TNOs found | Notes |
|---|---|---:|---|
| Cerro Tololo | 807 | 340 | Best archive we have not tried: 93,469 raw Mosaic II sky frames at [NOIRLab](https://astroarchive.noirlab.edu/), from before DECam |
| Pan-STARRS | F51, F52 | 306 | r about 21.8 (C). Public images are F51 only, 2009–2015, [Pan-STARRS section](#pan-starrs1-18-m-hawaii) |
| Kitt Peak | 695 | 285 | Use Mosaic-1: 41,491 raw sky frames at NOIRLab, 25,382 of them within 30° of the equator. Of 71,255 Mosaic-3 frames, 91% are north of Dec +30°, away from the ecliptic |
| ESO | 262, 309, 809 | 55 | The older Wide Field Imager (809) can be searched like [VST](#vst-omegacam-26-m-chile) |
| NEAT Palomar | 644 | 19 | V about 20 (C), 2001–2003 |
| Spacewatch | 291, 691 | 14 | V about 21.7 (C), 2003–2016 |
| La Palma | 950 | 10 | Wide-field camera archive in Cambridge. Its page answers; no search tried |
| Sloan (SDSS) | 645 | 2 | About 22. Repeat visits mainly in Stripe 82 |
| Catalina | V00, G83, G96 (also 703, I52, V06) | 1 | Only the larger telescopes: Bok (V00), LBT (G83), Mt. Lemmon (G96). Bok and Mt. Lemmon also found 50 objects on the Centaur list |

### Only for an object already known

| Archive | MPC codes | TNOs found | Notes |
|---|---|---:|---|
| Hubble | 250 | 7 | Deep, tiny field |
| JWST | 274 | 0 | Deep, tiny field. A [dedicated search](https://arxiv.org/abs/2609.09044) found 27 TNOs in 0.05 deg², to about r 29.8; the MPC count here does not show them |
| Gemini North, Gemini South | T15, I11 | 0 | Small fields. The archive asks us for a login |
| SOAR | I33 | 0 | Small field |
| ZTF | I41 | 1 | Bright objects only, about 20.5, [ZTF section](#ztf-12-m-california) |
| SkyMapper | Q55 | 0 | Bright objects only, about 20–22 in the main survey (C), [SkyMapper section](#skymapper-13-m-australia) |

### Recheck later

| Archive | MPC codes | Notes |
|---|---|---|
| Euclid | 273 | Deep and wide. Release 1 covers COSMOS and C3 but not the centres of E1, S2 or X3, [Euclid section](#euclid-12-m-space) |
| Roman | 289 | Still being commissioned. Recheck when the first Galactic bulge images are public: the [bulge survey](https://arxiv.org/abs/2505.10574) images six fields about every 12 minutes, about 6° from the ecliptic. The star fields are very crowded and the area is small. No date found for the first bulge season |
| NEO Surveyor | C58 | Launch [no earlier than September 2027](https://www.ipac.caltech.edu/project/neo-surveyor). Built for near-Earth objects |

### Not useful for TNOs

| Archive | MPC codes | Why |
|---|---|---|
| ATLAS | M22, R17, T05, T08, W68 | Too shallow. No TNOs found |
| Haleakala NEAT/GEODSS | 566 | V about 19 (C) |
| Lowell LONEOS | 699 | V about 18–19 (C) |
| Siding Spring | 413, E12 | One TNO, in 1995 |
| Perth, Bickley | 323 | No TNOs found |
| Asiago, Cima Ekar | 098, 209 | No TNOs found |
| ESA telescopes | 033, 204, 246, B63, J04, J75, L80, Q12, W57, W98, Z33, Z58, Z84 | Mostly small telescopes. No TNOs found |
| Las Cumbres (LCO) | E10, F65, K91, K92, K93, L09, Q58, Q63, Q64, T03, T04, V37, V38, V39, W85, W86, W87, W89, W97, Z17, Z21, Z24, Z31 | Small follow-up telescopes, 0.4–2 m. No TNOs found |
| Gaia | 258 | Star catalogue, no survey images to search |
| TESS | C57 | Very large pixels. A [stacking search](https://arxiv.org/abs/2010.13791) recovered known objects to V 22.3, but its new candidates were [questioned](https://arxiv.org/abs/2204.02230) |
| WISE / NEOWISE | C51 | TNOs are too cold and faint for it, [infrared section](#infrared-surveys-wise-iras-akari) |
| Spitzer | 245 | Infrared, small field |
| NEOSSat | C53 | Small satellite telescope |
| SOHO, STEREO | 249, C49, C50 | Watch the Sun |

### Productive sites missing from the MPC's list

| Site | MPC codes | TNOs found |
|---|---|---:|
| Palomar | 675 | 36 |
| Magellan and Las Campanas | 268, 269, 304 | 30 |
| KMTNet | W93 | 21 |
| Apache Point | 705 | 16 |

**VST's code is X11, not 309.** 309 is Cerro Paranal in general. Our local VST files use 309, so change it before sending any VST position to the MPC.

## Reference services

These give known objects, orbits and star positions, not images.

| Service | Use | On 24 December |
|---|---|---|
| [Minor Planet Center](https://www.minorplanetcenter.net/) | Known orbits, unlinked detections, reporting | Answers |
| [JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) | Predicted positions, spacecraft positions | Answers |
| [SkyBoT](https://ssp.imcce.fr/webservices/skybot/) | Known objects in a field | Answers |
| [Gaia](https://gea.esac.esa.int/archive/) | Star positions. [Release 4](https://www.cosmos.esa.int/web/gaia/data-release-4) came out on 2 December 2026 | Page answers, but two test queries failed (error 503) |
| [Skydex](https://skydex.org) | Objects others have posted. Check a [local copy](../scripts/README.md#rubin-alerts-rubin-a-feasibility-question-still-open) before calling a lead new | Not checked |

## Not checked

- Whether Subaru HSC and SkyMapper are observing now.
- A real SMOKA search or data request.
- Actual downloads. Only searches and listings were tested.
- Total sky area with public VST or CFHT images.
- Euclid coverage away from the field centres above.
- Depth and sky coverage of the older Mosaic and Wide Field Imager images.
