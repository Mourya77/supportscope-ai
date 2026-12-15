"""Canned suggested responses per intent.

These are routing aids for a support agent (or a first automated reply),
not account actions. They never claim anything was done to the customer's
account. Intents without a specific template get an honest generic reply
that names the topic and asks for the detail an agent would need.
"""
from __future__ import annotations

_TEMPLATES: dict[str, str] = {
    # --- Critical intents: human takes over, template sets expectations ---
    "lost_or_stolen_card": (
        "I'm sorry to hear that. A specialist will help you freeze the card "
        "and order a replacement right away. If you can, freeze the card "
        "in the app now (Card > Freeze) while you wait."
    ),
    "lost_or_stolen_phone": (
        "A specialist will help secure your account and move access to a "
        "new device. Please do not share any codes sent to the lost phone."
    ),
    "compromised_card": (
        "Treat the card as unsafe: a specialist will freeze it, review "
        "recent transactions with you, and issue a new card number."
    ),
    "card_payment_not_recognised": (
        "A specialist will review this payment with you and open a dispute "
        "if it was not made by you. Keep any receipts or messages about it."
    ),
    "cash_withdrawal_not_recognised": (
        "A specialist will review this withdrawal with you and open a "
        "dispute if you did not make it."
    ),
    "direct_debit_payment_not_recognised": (
        "A specialist will check this direct debit with you, cancel it if "
        "needed, and explain how to claim a refund from the merchant."
    ),
    "transaction_charged_twice": (
        "A specialist will check whether this is a duplicate charge or a "
        "temporary hold, and refund a true duplicate."
    ),
    "extra_charge_on_statement": (
        "A specialist will go through the extra charge with you and open a "
        "dispute if it should not be there."
    ),
    "wrong_amount_of_cash_received": (
        "A specialist will raise a claim with the ATM operator for the "
        "difference. Note the ATM location, date, and amount if you can."
    ),
    # --- Common routine intents ---
    "card_arrival": (
        "Your card should arrive within the delivery window shown in the "
        "app (Card > Delivery). If that date has passed, tell us and we "
        "will reissue it."
    ),
    "card_delivery_estimate": (
        "The estimated delivery date for your card is shown in the app "
        "under Card > Delivery."
    ),
    "activate_my_card": (
        "You can activate the card in the app: Card > Activate, then enter "
        "the card details or scan it."
    ),
    "card_not_working": (
        "Check the card is activated and not frozen in the app, and that "
        "online/contactless payments are enabled. If it still fails, tell "
        "us where it was declined."
    ),
    "change_pin": "You can change your PIN at most ATMs or in the app under Card > PIN.",
    "pin_blocked": (
        "A blocked PIN usually unblocks after 24 hours, or instantly in "
        "the app under Card > PIN > Unblock."
    ),
    "passcode_forgotten": (
        "Tap 'Forgot passcode' on the login screen and follow the identity "
        "check to set a new one."
    ),
    "exchange_rate": (
        "The live exchange rate and any fee are shown before you confirm "
        "an exchange in the app (Exchange > select currencies)."
    ),
    "exchange_via_app": (
        "Open Exchange in the app, choose the currencies and amount, and "
        "confirm — the rate shown is the rate you get."
    ),
    "transfer_timing": (
        "Most transfers arrive within minutes; some banks take up to one "
        "business day. The app shows the status under the transaction."
    ),
    "pending_transfer": (
        "A pending transfer is still being processed by the receiving "
        "bank. It usually completes within one business day."
    ),
    "failed_transfer": (
        "If a transfer failed, the money returns to your account "
        "automatically, usually within one business day. Check the "
        "transaction in the app for the failure reason."
    ),
    "cancel_transfer": (
        "A completed transfer usually cannot be cancelled. If it is still "
        "pending, open it in the app to see if cancellation is available."
    ),
    "request_refund": (
        "Refunds are issued by the merchant. Ask the merchant first; if "
        "they refuse or do not reply within 14 days, send us the details "
        "and we can open a dispute."
    ),
    "refund_not_showing_up": (
        "Once a merchant sends a refund it can take 3-5 business days to "
        "appear. The app shows it as pending when we receive notice."
    ),
    "top_up_failed": (
        "A failed top-up is not charged, or is refunded automatically. "
        "Check your card details and try again, or use a bank transfer."
    ),
    "top_up_limits": "Your top-up limits are shown in the app under Account > Limits.",
    "balance_not_updated_after_bank_transfer": (
        "Bank transfers can take a few hours to reflect. If it has been "
        "more than one business day, send us the transfer confirmation."
    ),
    "declined_card_payment": (
        "The decline reason is shown on the transaction in the app — "
        "common causes are insufficient balance, limits, or a frozen card."
    ),
    "declined_transfer": (
        "The app shows why the transfer was declined on the transaction "
        "detail. Check the recipient details and your balance, then retry."
    ),
    "terminate_account": (
        "You can close the account in the app under Settings > Close "
        "account once the balance is zero and no payments are pending."
    ),
    "verify_my_identity": (
        "Open the app and follow the identity verification prompt — you "
        "will need a photo ID and a selfie."
    ),
    "age_limit": "You must be 18 or older to open an account.",
    "atm_support": (
        "You can withdraw cash at any ATM that accepts your card network. "
        "Fees, if any, are shown in the app under Card > ATM."
    ),
    "getting_virtual_card": (
        "Create a virtual card in the app under Card > Add card > Virtual. "
        "It is ready to use online immediately."
    ),
    "get_physical_card": (
        "Order a physical card in the app under Card > Add card > "
        "Physical, and confirm your delivery address."
    ),
    "order_physical_card": (
        "Order a physical card in the app under Card > Add card > "
        "Physical, and confirm your delivery address."
    ),
}


def _humanize(intent: str) -> str:
    return intent.replace("_", " ").strip(" ?").lower()


def suggested_response(intent: str, action: str = "auto_resolve") -> str:
    """Return the canned response for an intent.

    Escalated cases get a handover line first so the customer knows a
    human is taking over, then the intent-specific guidance.
    """
    body = _TEMPLATES.get(intent)
    if body is None:
        body = (
            f"Thanks for your message about {_humanize(intent)}. "
            "Could you share a few more details so we can help with "
            "exactly that?"
        )
    if action == "escalate":
        return (
            "I've passed this to a specialist who will take it from here. "
            + body
        )
    return body


def has_specific_template(intent: str) -> bool:
    return intent in _TEMPLATES
