---
title: Single sign-on (SSO)
access: public
---
# Single sign-on (SSO)

Single sign-on lets your team sign in to Pennant with your company's identity provider instead of a Pennant password. SSO is available on the Team plan.

## Supported providers

Pennant supports SAML 2.0. We have step-by-step guides for Okta, Microsoft Entra ID and Google Workspace; other SAML providers work with the same settings.

## Set up SSO

An Admin opens Settings → Security → Single sign-on, copies Pennant's sign-in URL and entity ID into the identity provider, and pastes the provider's metadata URL back into Pennant. Before turning SSO on for everyone, use Test connection with your own account.

## Enforce SSO

When SSO is enforced, members can no longer sign in with a password or Google. The workspace Owner can still sign in with a password, so you are not locked out if the identity provider has an outage.

## Automatic member management (SCIM)

With SCIM, people added to the Pennant app in your identity provider get a Pennant account automatically, and people removed there lose access to the workspace within an hour.
