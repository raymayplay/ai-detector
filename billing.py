"""Stripe subscription billing.

Environment variables:
  STRIPE_SECRET_KEY       sk_live_... / sk_test_...
  STRIPE_WEBHOOK_SECRET   whsec_... (from the webhook endpoint you create in Stripe)
  STRIPE_PRICE_CREATOR    price_... (recurring monthly price for the Creator plan)
  STRIPE_PRICE_STUDIO     price_... (recurring monthly price for the Studio plan)
  PUBLIC_BASE_URL         optional, e.g. https://your-domain.com (defaults to request host)
"""

from __future__ import annotations

import os
from typing import Optional

import accounts

try:
    import stripe
except ImportError:  # pragma: no cover
    stripe = None


def price_ids() -> dict:
    return {
        "creator": os.environ.get("STRIPE_PRICE_CREATOR", ""),
        "studio": os.environ.get("STRIPE_PRICE_STUDIO", ""),
    }


def plan_for_price(price_id: str) -> Optional[str]:
    for plan, pid in price_ids().items():
        if pid and pid == price_id:
            return plan
    return None


def configured() -> bool:
    return bool(stripe and os.environ.get("STRIPE_SECRET_KEY") and all(price_ids().values()))


def _client():
    stripe.api_key = os.environ["STRIPE_SECRET_KEY"]
    return stripe


def create_checkout_session(user: dict, plan: str, base_url: str) -> str:
    """Create a Stripe Checkout session for a subscription and return its URL."""
    if plan not in accounts.PAID_PLANS:
        raise ValueError("Unknown plan.")
    s = _client()
    customer_id = user.get("stripe_customer_id")
    if not customer_id:
        customer = s.Customer.create(email=user["email"], metadata={"user_id": str(user["id"])})
        customer_id = customer["id"]
        accounts.set_stripe_customer(user["id"], customer_id)
    session = s.checkout.Session.create(
        mode="subscription",
        customer=customer_id,
        client_reference_id=str(user["id"]),
        line_items=[{"price": price_ids()[plan], "quantity": 1}],
        allow_promotion_codes=True,
        success_url=f"{base_url}/?checkout=success",
        cancel_url=f"{base_url}/?checkout=cancelled#pricing",
        subscription_data={"metadata": {"user_id": str(user["id"]), "plan": plan}},
        metadata={"user_id": str(user["id"]), "plan": plan},
    )
    return session["url"]


def create_portal_session(user: dict, base_url: str) -> str:
    if not user.get("stripe_customer_id"):
        raise ValueError("No billing account yet.")
    session = _client().billing_portal.Session.create(
        customer=user["stripe_customer_id"], return_url=f"{base_url}/#pricing"
    )
    return session["url"]


def _apply_subscription(sub: dict, fallback_user_id: Optional[int] = None) -> None:
    customer_id = sub.get("customer")
    user = accounts.find_user_by_customer(customer_id) if customer_id else None
    if user is None:
        uid = (sub.get("metadata") or {}).get("user_id") or fallback_user_id
        user = accounts.get_user(int(uid)) if uid else None
    if user is None:
        return
    items = ((sub.get("items") or {}).get("data")) or []
    price_id = (items[0].get("price") or {}).get("id") if items else None
    plan = plan_for_price(price_id) or (sub.get("metadata") or {}).get("plan") or "free"
    status = sub.get("status")
    period_end = sub.get("current_period_end") or (items[0].get("current_period_end") if items else None)
    if status in ("canceled", "incomplete_expired", "unpaid"):
        plan = "free"
    accounts.update_subscription(
        user["id"], plan=plan, status=status, subscription_id=sub.get("id"),
        period_end=period_end, customer_id=customer_id,
    )


def handle_webhook(payload: bytes, signature: str) -> str:
    """Verify and apply a Stripe webhook. Returns a short status string."""
    secret = os.environ.get("STRIPE_WEBHOOK_SECRET")
    if not (stripe and secret):
        raise RuntimeError("Stripe webhook secret is not configured.")
    event = stripe.Webhook.construct_event(payload, signature, secret)  # raises on bad signature
    event = event.to_dict() if hasattr(event, "to_dict") else dict(event)
    if not accounts.mark_event_processed(event["id"]):
        return "duplicate"

    etype = event["type"]
    obj = event["data"]["object"]
    if etype == "checkout.session.completed" and obj.get("mode") == "subscription":
        uid = obj.get("client_reference_id")
        if uid and obj.get("customer"):
            accounts.set_stripe_customer(int(uid), obj["customer"])
        sub_id = obj.get("subscription")
        if sub_id and os.environ.get("STRIPE_SECRET_KEY"):
            sub = _client().Subscription.retrieve(sub_id)
            sub = sub.to_dict() if hasattr(sub, "to_dict") else dict(sub)
            _apply_subscription(sub, fallback_user_id=int(uid) if uid else None)
        return "checkout_applied"
    if etype in ("customer.subscription.created", "customer.subscription.updated",
                 "customer.subscription.deleted"):
        _apply_subscription(obj)
        return "subscription_applied"
    return "ignored"
