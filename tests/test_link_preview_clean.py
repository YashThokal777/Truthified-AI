from src.resolve.link_preview import clean_title, clean_url


def test_clean_url_drops_ad_tracking_so_no_ampersand_survives():
    u = ("https://www.croma.com/apple-iphone-17-256gb-black-/p/324530?utm_source=google"
         "&utm_medium=ps&gad_source=1&gclid=CjwK")
    assert clean_url(u) == "https://www.croma.com/apple-iphone-17-256gb-black-/p/324530"


def test_clean_url_keeps_a_single_real_parameter_and_drops_a_multi_parameter_query():
    assert clean_url("https://x.in/p?variant=12&utm_source=a") == "https://x.in/p?variant=12"
    assert "&" not in clean_url("https://x.in/p?a=1&b=2&utm_source=a")


def test_clean_title_strips_shop_boilerplate():
    assert clean_title("Buy Apple iPhone 17 (256GB, Black) Online - Croma") == "Apple iPhone 17 (256GB, Black)"
    assert clean_title("boAt Rockerz 255 Pro+") == "boAt Rockerz 255 Pro+"
