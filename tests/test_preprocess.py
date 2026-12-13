import pytest

from scamshield.text.preprocess import mask_pii, normalize


@pytest.mark.parametrize("text", [
    "Click http://bad.example/login NOW", "Call 9876543210 or +91 9876543210", "  A/c 123456789012  ", "", "Hello",
])
def test_normalize_is_idempotent(text):
    assert normalize(normalize(text)) == normalize(text)


def test_normalize_replaces_url_phone_and_account():
    out = normalize("Visit www.fake-bank.example and call 9876543210, a/c 123456789012")
    assert "urltoken" in out and "phonetoken" in out and "numbertoken" in out
    assert "9876543210" not in out and "fake-bank" not in out


def test_mask_pii_hides_mobile_and_account_numbers():
    out = mask_pii("Call 9876543210 or send to 123456789012 now")
    assert "9876543210" not in out and "123456789012" not in out
    assert "[PHONE]" in out and "[NUMBER]" in out


def test_mask_pii_keeps_short_numbers_like_otp_and_amounts():
    assert mask_pii("Your OTP is 482913, pay Rs 500") == "Your OTP is 482913, pay Rs 500"


def test_mask_pii_with_country_code():
    assert "[PHONE]" in mask_pii("+919876543210")


def test_empty_and_whitespace_input_do_not_crash():
    assert normalize("") == "" and normalize("   \n\t ") == ""
    assert mask_pii("") == ""
