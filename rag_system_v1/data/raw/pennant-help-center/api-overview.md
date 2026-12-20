---
title: The Pennant API
access: public
---
# The Pennant API

The Pennant REST API lets your own programs read and write notes, tasks and folders. The API is available on the Plus and Team plans.

## API keys

Create a key in Settings → Developer → API keys. A key belongs to the workspace and has read-only or read-and-write access. Send it in the Authorization header as Bearer followed by the key. Anyone with the key can act on your workspace, so do not put it in code you share.

## Rate limits

The API allows 60 requests per minute per workspace on the Plus plan and 300 requests per minute on the Team plan. Every response includes the headers X-RateLimit-Remaining and X-RateLimit-Reset.

## Pagination

Lists return up to 100 items per page. When there are more, the response includes a next_cursor value; send it as the cursor parameter to get the next page.

## Base URL

All requests go to https://api.pennant.example/v1.
