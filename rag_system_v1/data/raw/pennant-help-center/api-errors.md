---
title: API error codes
access: public
---
# API error codes

When a request fails, the API answers with an HTTP status code and a JSON body with an error field that explains the problem.

## Errors in your request

400 Bad Request: the body is not valid JSON or a required field is missing. 401 Unauthorized: the API key is missing, wrong or deleted. 403 Forbidden: the key is valid but read-only, or it cannot open that folder. 404 Not Found: the note or task does not exist or was deleted.

## 409 Conflict

The note was changed after you read it. Send the version number you read in the If-Match header; if you get 409, read the note again and repeat your change on the new version.

## 429 Too Many Requests

You went over the rate limit for your plan. Wait the number of seconds given in the Retry-After header, then send the request again. Sending more requests while you are limited does not reset the wait.

## 500 and 503

Something went wrong on our side. Try again after a short wait and check status.pennant.example.
