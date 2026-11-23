import json
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from bs4 import BeautifulSoup


def mubawab_scraper(url, file=None):
    links = []
    if file == None:
        known_links = set()
    else:
        with open(file, "r") as f:
            known_links = set(json.load(f))

    html = urllib.request.urlopen(url).read()
    soup = BeautifulSoup(html, "html.parser")
    url_map = soup.find("input", id="pageUrlMap")
    pages = json.loads(url_map["value"])

    for page in pages:
        try:
            html = urllib.request.urlopen(pages[page]).read()
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"Error {e} : page {page} failed")
            continue

        soup = BeautifulSoup(html, "html.parser")

        ad_list = soup.find_all("input", class_="adId")
        links_list = [ad.parent.attrs["linkref"] for ad in ad_list]
        new_links = [link for link in links_list if link not in known_links]

        if known_links and len(new_links) == 0:
            print(f"{page} pages retrieved, no new links")
            break

        links += new_links
        print(f"page {page} retrieved")
        time.sleep(0.3)

    return links


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

discarded_lock = threading.Lock()


def log_discarded(discarded_list, index, url, reason):
    with discarded_lock:
        discarded_list.append({"index": index, "url": url, "reason": reason})


def mubawab_offer_scraper(url, offers_json, index, discarded_list):
    time.sleep(random.uniform(0.3, 0.8))

    req = urllib.request.Request(url, headers=HEADERS)
    try:
        html = urllib.request.urlopen(req, timeout=10).read()
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        log_discarded(discarded_list, index, url, f"network_error: {e}")
        return
    except TimeoutError:
        log_discarded(discarded_list, index, url, "timeout")
        return

    soup = BeautifulSoup(html, "html.parser")

    offer_info = soup.find("script", type="application/ld+json")
    if offer_info is None:
        log_discarded(discarded_list, index, url, "no_ld_json")
        return

    try:
        offer_json = json.loads(offer_info.contents[0])
    except (json.JSONDecodeError, IndexError) as e:
        log_discarded(discarded_list, index, url, f"json_parse_error: {e}")
        return

    # --- hard-required fields: discard the offer if these fail ---
    try:
        price = offer_json["offers"]["price"]
        city = offer_json["itemOffered"]["address"]["addressLocality"]
    except KeyError as e:
        log_discarded(discarded_list, index, url, f"missing_required_field: {e}")
        return

    if not price:
        log_discarded(discarded_list, index, url, "empty_price_value")
        return

    # --- optional fields: keep the offer even if these are missing ---
    number_of_bedrooms = offer_json["itemOffered"].get("numberOfBedrooms")
    number_of_bathrooms = offer_json["itemOffered"].get("numberOfBathroomsTotal")
    house_size = offer_json["itemOffered"].get("floorSize", {}).get("value")

    if house_size is None:
        log_discarded(
            discarded_list, index, url, "missing_house_size"
        )  # logged, not discarded
    if number_of_bedrooms is None:
        log_discarded(discarded_list, index, url, "missing_bedrooms")
    if number_of_bathrooms is None:
        log_discarded(discarded_list, index, url, "missing_bathrooms")

    # --- district: best-effort extraction ---
    district = None
    address_tag = soup.find("h3", class_="greyTit")
    if address_tag:
        address = address_tag.get_text(separator=" ", strip=True)
        address = re.sub(r"\s+", " ", address)
        search = re.search(r"^.*?(?=\s+à)", address)
        if search:
            district = search.group(0)
        else:
            log_discarded(
                discarded_list, index, url, f"district_regex_miss: '{address}'"
            )
    else:
        log_discarded(discarded_list, index, url, "no_address_tag")

    offers_json[index] = {
        "url": url,
        "price": price,
        "number_of_bedrooms": number_of_bedrooms,
        "number_of_bathrooms": number_of_bathrooms,
        "house_size": house_size,
        "district": district,
        "city": city,
    }


def scrape_all_mubawab(urls, max_workers=8):
    offers_json = {}
    discarded_list = []
    total = len(urls)
    completed = 0
    start_time = time.time()
    progress_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                mubawab_offer_scraper, url, offers_json, i, discarded_list
            ): i
            for i, url in enumerate(urls)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                future.result()
            except Exception as e:  # noqa: BLE001 - one bad offer must not stop the whole scrape
                log_discarded(discarded_list, idx, urls[idx], f"unhandled_error: {e}")

            with progress_lock:
                completed += 1
                if completed % 50 == 0 or completed == total:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed
                    remaining = (total - completed) / rate if rate > 0 else 0
                    print(
                        f"[{completed}/{total}] {rate:.2f} req/s | "
                        f"elapsed: {elapsed / 60:.1f} min | "
                        f"ETA: {remaining / 60:.1f} min remaining"
                    )

    print(
        f"Scraped: {len(offers_json)} | Discarded/flagged entries: {len(discarded_list)}"
    )
    return offers_json, discarded_list
