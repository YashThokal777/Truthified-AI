

def test_identity_conflict_rejects_accessory_for_the_queried_product():
    from src.collect.amazon_in_opencli import _identity_conflict
    assert _identity_conflict("raspberry pi 400",
                              "PiBox India Micro HDMI Cable for Raspberry Pi 4/400, 2 Meter, 4K")
    assert _identity_conflict("raspberry pi 400", "Case for Raspberry Pi 400 Keyboard")
    assert not _identity_conflict("raspberry pi 400", "Raspberry Pi 400 Personal Computer Kit, UK")
    assert not _identity_conflict("boat airdopes 141", "boAt Airdopes 141 TWS Earbuds with Charging Case")
    assert not _identity_conflict("raspberry pi 4 hdmi cable", "Micro HDMI Cable for Raspberry Pi 4")


def test_identity_conflict_rejects_accessory_without_for_in_head():
    from src.collect.amazon_in_opencli import _identity_conflict
    assert _identity_conflict("raspberry pi 400", "Micro HDMI to HDMI Cable,4K 60Hz,1.5Mtr, Compatible for Raspberry Pi 4")
    assert _identity_conflict("raspberry pi 400", "15W Official USB-C Power Supply | 5.1V 3A Black Adapter")
    assert not _identity_conflict("noise buds vs104", "Noise Buds VS104 with Charging Case, 45H Playtime")
