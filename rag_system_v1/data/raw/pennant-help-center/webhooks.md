---
title: Webhooks
access: public
---
# Webhooks

A webhook sends a message to your server when something happens in Pennant, so your program does not have to keep asking the API.

## Events

You can subscribe to note.created, note.updated, note.deleted, task.completed and member.added. Add a webhook in Settings → Developer → Webhooks with an HTTPS address and the events you want.

## Checking that a message came from Pennant

Every webhook request has a Pennant-Signature header. It is an HMAC-SHA256 of the request body, made with the signing secret shown when you created the webhook. Compute the same value on your server and reject requests where it does not match.

## Retries

Your server must answer with a 2xx status within 10 seconds. If it does not, Pennant tries again up to 5 times over 24 hours, waiting longer each time. After the last try the event is dropped and shown as failed in the webhook log.
