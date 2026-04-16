const { DynamoDBClient } = require("@aws-sdk/client-dynamodb");
const { DynamoDBDocumentClient, TransactWriteCommand } = require("@aws-sdk/lib-dynamodb");
const { LambdaClient, InvokeCommand } = require("@aws-sdk/client-lambda");
const { ok, badRequest, internalError, unauthorized } = require("../lib/http");
const { correlationId, parseJsonBody, requireApiKey } = require("../lib/request");
const { required } = require("../lib/env");

const db = DynamoDBDocumentClient.from(new DynamoDBClient({}), {
  marshallOptions: { removeUndefinedValues: true },
});
const lambda = new LambdaClient({});

exports.handler = async (event) => {
  const reqId = correlationId(event);
  try {
    if (!requireApiKey(event)) {
      return unauthorized("Missing/invalid API key", reqId);
    }

    const body = parseJsonBody(event);
    const {
      deviceId,
      eventTs,
      eventId,
      eventType,
      sessionId,
      roomName,
      s3Keys,
      durationSec,
      uploadStatus,
    } = body;

    if (!deviceId || !eventTs || !eventId || !eventType) {
      return badRequest("deviceId, eventTs, eventId, and eventType are required", reqId);
    }

    const item = {
      deviceId,
      eventTs,
      eventId,
      eventType,
      sessionId,
      roomName,
      s3Keys,
      durationSec,
      uploadStatus: uploadStatus || "pending",
      createdAt: new Date().toISOString(),
      gsi1pk: sessionId || "none",
      gsi1sk: eventTs,
      gsi2pk: eventType,
      gsi2sk: eventTs,
    };

    await db.send(
      new TransactWriteCommand({
        TransactItems: [
          {
            Put: {
              TableName: required("EVENT_ID_TABLE"),
              Item: {
                eventId,
                createdAt: item.createdAt,
              },
              ConditionExpression: "attribute_not_exists(eventId)",
            },
          },
          {
            Put: {
              TableName: required("EVENTS_TABLE"),
              Item: item,
              ConditionExpression: "attribute_not_exists(deviceId) AND attribute_not_exists(eventTs)",
            },
          },
        ],
      })
    );

    // Lab 9: Auto-trigger bird species classification for snapshot events
    if (eventType === "snapshot" && s3Keys && s3Keys.snapshot) {
      try {
        const classifyFnName = process.env.CLASSIFY_BIRD_FUNCTION;
        if (classifyFnName) {
          await lambda.send(
            new InvokeCommand({
              FunctionName: classifyFnName,
              InvocationType: "Event", // async — don't wait for result
              Payload: JSON.stringify({
                body: JSON.stringify({
                  s3Key: s3Keys.snapshot,
                  deviceId,
                  eventId,
                }),
                headers: { "x-api-key": process.env.DEVICE_API_KEY || "" },
              }),
            })
          );
          console.log("Triggered bird classification for event", eventId);
        }
      } catch (classifyErr) {
        console.warn("Failed to trigger bird classification:", classifyErr.message);
        // Don't fail the event creation if classification trigger fails
      }
    }

    return ok({ eventId, created: true, correlationId: reqId });
  } catch (err) {
    if (err.name === "ConditionalCheckFailedException" || err.name === "TransactionCanceledException") {
      return ok({ created: false, duplicate: true, correlationId: reqId });
    }
    console.error("createEvent failed", { reqId, err });
    return internalError("Failed to write event", reqId);
  }
};
