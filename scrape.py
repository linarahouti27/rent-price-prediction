import json

from src.scraping.avito import avito_link_scrapper, avito_post_scraper
from src.scraping.mubawab import mubawab_scraper, scrape_all_mubawab

MUBAWAB_ENDPOINT = "https://www.mubawab.ma/fr/ct/"
MUBAWAB_FILTER = "/immobilier-a-louer-all:o:n:sc:apartment-rent,house-rent,villa-rent"
MUBAWAB_CITIES = ["rabat", "casablanca", "tanger", "marrakech", "agadir"]

AVITO_CITY_URLS = {
    "agadir": "https://www.avito.ma/fr/agadir/appartements-%C3%A0_louer",
    "marrakech": "https://www.avito.ma/fr/marrakech/appartements-%C3%A0_louer",
    "rabat": "https://www.avito.ma/fr/rabat/appartements-%C3%A0_louer",
    "tanger": "https://www.avito.ma/fr/tanger/appartements-%C3%A0_louer",
}


def scrape_mubawab():
    for ville in MUBAWAB_CITIES:
        url = MUBAWAB_ENDPOINT + ville + MUBAWAB_FILTER
        print(f"Scraping Mubawab links: {ville}")
        links = mubawab_scraper(url)

        with open(f"data/raw/mubawab_{ville}_links.json", "w") as f:
            json.dump(links, f, indent=4)

        print(f"Scraping Mubawab offers: {ville}")
        offers, discarded = scrape_all_mubawab(links, max_workers=8)

        with open(f"data/raw/mubawab_{ville}_offers.json", "w") as f:
            json.dump(offers, f, indent=4)

        with open(f"data/raw/mubawab_{ville}_discarded.json", "w") as f:
            json.dump(discarded, f, indent=4)


def scrape_avito():
    for ville, url in AVITO_CITY_URLS.items():
        print(f"Scraping Avito links: {ville}")
        links = avito_link_scrapper(url)

        with open(f"data/raw/avito_{ville}_links.json", "w") as f:
            json.dump(links, f, indent=4)

        print(f"Scraping Avito offers: {ville}")
        offers = avito_post_scraper(links, max_workers=8)

        with open(f"data/raw/avito_{ville}_offers.json", "w") as f:
            json.dump(offers, f, indent=4)


def main():
    scrape_mubawab()
    scrape_avito()


if __name__ == "__main__":
    main()
