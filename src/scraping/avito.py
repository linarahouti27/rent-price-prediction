import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from bs4 import BeautifulSoup

from src.scraping.constants import HEADERS


def avito_link_scrapper(url):
    page = 1
    query = {"has_price": "true", "o": page}
    response = requests.get(url, params=query, headers=HEADERS, timeout=10)
    html = response.text
    soup = BeautifulSoup(html, "html.parser")
    last_page = soup.find("span", class_="sc-17eawzi-2 bxfULL")
    links = set()
    while not last_page:
        a = soup.find_all("a", class_="sc-j5d10c-0 PSCvD")
        if a:
            for ad in a:
                links.add(ad.attrs["href"])
        else:
            print(f"Error on finding posts in page {page}")
        print(f"page {page} retrieved")
        page += 1
        query["o"] = page
        response = requests.get(url, params=query, headers=HEADERS, timeout=10)
        html = response.text
        soup = BeautifulSoup(html, "html.parser")
        last_page = soup.find("span", class_="sc-17eawzi-2 bxfULL")
        time.sleep(0.5)
    return list(links)


def parse_price(text):
    digits = "".join(c for c in text if c.isdigit())
    return int(digits) if digits else None


def parse_district_city(text):
    match = re.search(r"^(.*?),\s*(.*)$", text)
    if not match:
        return None, None
    district = match.group(1).strip().title()
    city = match.group(2).strip().title()
    return district, city


def avito_offer_scraper(url, index, offers, session):
    time.sleep(random.uniform(0.3, 0.8))

    try:
        response = session.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException:
        return  # genuine failure — no page content to extract, offer is skipped

    soup = BeautifulSoup(response.content, "html.parser")
    categories = ["Chambres", "Salle de bain", "Surface habitable", "Surface totale"]

    offer = {}

    offer["url"] = url
    # --- price ---
    price_tag = soup.find("p", class_="sc-1x0vz2r-0 lnEFFR sc-16573058-12 keWYVs")
    offer["price"] = parse_price(price_tag.get_text()) if price_tag else None

    # --- optional numeric fields: bedrooms, bathrooms, both surface types ---
    spans = soup.find_all("span", class_="sc-1x0vz2r-0 bXFCIH")
    for span_tag in spans:
        cat = span_tag.get_text()
        if cat in categories:
            try:
                value_text = span_tag.previous_sibling.get_text()
                offer[cat] = int(value_text)
            except (AttributeError, ValueError):
                offer[cat] = None

    for cat in categories:
        if cat not in offer:
            offer[cat] = None

    # unify into a single house_size field: prefer "habitable" over "totale"
    if offer["Surface habitable"] is not None:
        offer["house_size"] = offer["Surface habitable"]
    elif offer["Surface totale"] is not None:
        offer["house_size"] = offer["Surface totale"]
    else:
        offer["house_size"] = None

    offer.pop("Surface totale")
    offer.pop("Surface habitable")

    offer["number_of_bedrooms"] = offer.pop("Chambres")
    offer["number_of_bathrooms"] = offer.pop("Salle de bain")

    # --- district/city ---
    address_tag = soup.find("span", class_="sc-16573058-17 gLkxLA")
    if address_tag:
        district, city = parse_district_city(address_tag.get_text())
        offer["district"] = district
        offer["city"] = city
    else:
        offer["district"] = None
        offer["city"] = None

    offers[index] = offer


def avito_post_scraper(links, max_workers=8):
    offers = {}
    session = requests.Session()
    session.headers.update(HEADERS)

    start_time = time.time()
    total = len(links)
    completed = 0
    progress_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(avito_offer_scraper, url, i, offers, session): i
            for i, url in enumerate(links)
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                future.result(timeout=15)
            except Exception as e:  # noqa: BLE001 - one bad offer must not stop the whole scrape
                print(f"[{idx}] Unhandled error: {e}")

            with progress_lock:
                completed += 1
                if completed % 50 == 0 or completed == total:
                    elapsed = time.time() - start_time
                    rate = completed / elapsed if elapsed > 0 else 0
                    remaining = (total - completed) / rate if rate > 0 else 0
                    print(
                        f"[{completed}/{total}] {rate:.2f} req/s | "
                        f"elapsed: {elapsed / 60:.1f} min | ETA: {remaining / 60:.1f} min remaining"
                    )

    print(f"Scraped: {len(offers)} / {total}")
    return offers
