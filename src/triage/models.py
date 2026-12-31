"""Data contracts shared by the producer, the stream and the evaluation."""

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

# The 77 intents come from Banking77. The seven teams are our own grouping.
TEAM_INTENTS = {
    "cards": """
        activate_my_card apple_pay_or_google_pay card_about_to_expire card_acceptance card_arrival
        card_delivery_estimate card_linking card_not_working change_pin contactless_not_working
        disposable_card_limits get_disposable_virtual_card get_physical_card getting_spare_card
        getting_virtual_card order_physical_card pin_blocked supported_cards_and_currencies
        virtual_card_not_working visa_or_mastercard""",
    "card-payments": """
        card_payment_fee_charged card_payment_wrong_exchange_rate declined_card_payment
        extra_charge_on_statement pending_card_payment refund_not_showing_up request_refund
        reverted_card_payment transaction_charged_twice""",
    "cash": """
        atm_support card_swallowed cash_withdrawal_charge declined_cash_withdrawal
        pending_cash_withdrawal wrong_amount_of_cash_received
        wrong_exchange_rate_for_cash_withdrawal""",
    "transfers": """
        balance_not_updated_after_bank_transfer beneficiary_not_allowed cancel_transfer
        declined_transfer failed_transfer pending_transfer receiving_money transfer_fee_charged
        transfer_into_account transfer_not_received_by_recipient transfer_timing""",
    "top-ups": """
        automatic_top_up balance_not_updated_after_cheque_or_cash_deposit pending_top_up
        top_up_by_bank_transfer_charge top_up_by_card_charge top_up_by_cash_or_cheque top_up_failed
        top_up_limits top_up_reverted topping_up_by_card verify_top_up""",
    "accounts": """
        age_limit country_support edit_personal_details exchange_charge exchange_rate
        exchange_via_app fiat_currency_support passcode_forgotten terminate_account
        unable_to_verify_identity verify_my_identity verify_source_of_funds why_verify_identity""",
    "security": """
        card_payment_not_recognised cash_withdrawal_not_recognised compromised_card
        direct_debit_payment_not_recognised lost_or_stolen_card lost_or_stolen_phone""",
}
_team_by_name = {i: team for team, names in TEAM_INTENTS.items() for i in names.split()}
Intent = StrEnum("Intent", {name.upper(): name for name in sorted(_team_by_name)})
TEAM = {intent: _team_by_name[intent.value] for intent in Intent}

Urgency = Literal["low", "medium", "high"]
Status = Literal["routed", "review", "failed"]


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: str = Field(min_length=1)
    sent_at: AwareDatetime
    text: str = Field(min_length=1)


class ModelOutput(BaseModel):
    """What a classifier must return. Anything else is rejected."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    second_choice: Intent | None = None
    summary: str = Field(min_length=1, max_length=400)
    urgency: Urgency
    quote: str = Field(min_length=1)


class Decision(BaseModel):
    message_id: str
    status: Status
    intent: Intent | None = None
    team: str | None = None
    urgency: Urgency | None = None
    summary: str | None = None
    quote: str | None = None
    review_reasons: str = ""
    error: str | None = None
    model: str
    attempts: int
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    processed_at: datetime
