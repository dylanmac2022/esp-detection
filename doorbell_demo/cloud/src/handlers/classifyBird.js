/**
 * Bird Species Classification Lambda
 *
 * Triggered via API Gateway POST /classify-bird
 * Downloads a bird photo from S3, calls an external bird classification
 * service, and updates the DynamoDB event record with species info.
 *
 * For demo purposes, uses a lightweight classification approach:
 *   - Receives the S3 key and eventId
 *   - Downloads the image from S3
 *   - Calls the iNaturalist/eBird-style classification via AWS Rekognition labels
 *   - Returns species name + confidence
 *   - Updates the DynamoDB event record
 */

const { DynamoDBClient } = require("@aws-sdk/client-dynamodb");
const {
  DynamoDBDocumentClient,
  QueryCommand,
  UpdateCommand,
} = require("@aws-sdk/lib-dynamodb");
const { S3Client, GetObjectCommand } = require("@aws-sdk/client-s3");
const {
  RekognitionClient,
  DetectLabelsCommand,
} = require("@aws-sdk/client-rekognition");
const { ok, badRequest, internalError, unauthorized } = require("../lib/http");
const { correlationId, parseJsonBody, requireApiKey } = require("../lib/request");
const { required } = require("../lib/env");

const db = DynamoDBDocumentClient.from(new DynamoDBClient({}), {
  marshallOptions: { removeUndefinedValues: true },
});
const s3 = new S3Client({});
const rekognition = new RekognitionClient({});

/* Common bird species that Rekognition can identify */
const BIRD_LABELS = new Set([
  "Bird",
  "Cardinal",
  "Blue Jay",
  "Robin",
  "Sparrow",
  "Finch",
  "Woodpecker",
  "Hummingbird",
  "Crow",
  "Hawk",
  "Eagle",
  "Owl",
  "Dove",
  "Pigeon",
  "Parrot",
  "Pelican",
  "Flamingo",
  "Penguin",
  "Seagull",
  "Duck",
  "Goose",
  "Swan",
  "Heron",
  "Chickadee",
  "Wren",
  "Oriole",
  "Bluebird",
  "Warbler",
  "Goldfinch",
  "Starling",
  "Grackle",
  "Nuthatch",
  "Titmouse",
  "Kingfisher",
  "Mockingbird",
  "Thrush",
  "Tanager",
]);

exports.handler = async (event) => {
  const reqId = correlationId(event);
  try {
    if (!requireApiKey(event)) {
      return unauthorized("Missing/invalid API key", reqId);
    }

    const body = parseJsonBody(event);
    const { s3Key, deviceId, eventId } = body;

    if (!s3Key || !deviceId || !eventId) {
      return badRequest(
        "s3Key, deviceId, and eventId are required",
        reqId
      );
    }

    const bucket = required("MEDIA_BUCKET");

    // Step 1: Get the image from S3 for Rekognition analysis
    let species = "Unknown Bird";
    let speciesConfidence = 0;
    let allBirdLabels = [];

    try {
      // Use Rekognition to detect labels in the S3 image
      const detectResp = await rekognition.send(
        new DetectLabelsCommand({
          Image: {
            S3Object: {
              Bucket: bucket,
              Name: s3Key,
            },
          },
          MaxLabels: 20,
          MinConfidence: 30,
        })
      );

      // Find bird-specific labels
      const labels = detectResp.Labels || [];

      for (const label of labels) {
        const name = label.Name;
        const confidence = label.Confidence || 0;

        // Check if this is a bird-related label (but not the generic "Bird")
        if (BIRD_LABELS.has(name) && name !== "Bird") {
          allBirdLabels.push({ species: name, confidence });
        }

        // Also check parent categories for more specific bird species
        if (label.Parents) {
          for (const parent of label.Parents) {
            if (parent.Name === "Bird" && name !== "Bird") {
              allBirdLabels.push({ species: name, confidence });
            }
          }
        }
      }

      // Sort by confidence, pick the best match
      allBirdLabels.sort((a, b) => b.confidence - a.confidence);

      if (allBirdLabels.length > 0) {
        species = allBirdLabels[0].species;
        speciesConfidence = Math.round(allBirdLabels[0].confidence * 100) / 100;
      } else {
        // Check if at least "Bird" was detected
        const birdLabel = labels.find((l) => l.Name === "Bird");
        if (birdLabel) {
          species = "Bird (species unknown)";
          speciesConfidence = Math.round(birdLabel.Confidence * 100) / 100;
        }
      }
    } catch (rekErr) {
      console.error("Rekognition error:", rekErr.message);
      // Continue with unknown species rather than failing entirely
    }

    // Step 2: Look up the event in DynamoDB to get the eventTs (range key)
    const queryResp = await db.send(
      new QueryCommand({
        TableName: required("EVENTS_TABLE"),
        IndexName: "eventId-index",
        KeyConditionExpression: "eventId = :eid",
        ExpressionAttributeValues: { ":eid": eventId },
        Limit: 1,
      })
    );

    if (!queryResp.Items || queryResp.Items.length === 0) {
      return badRequest("Event not found: " + eventId, reqId);
    }

    const existingEvent = queryResp.Items[0];

    // Step 3: Update the event record with species classification
    await db.send(
      new UpdateCommand({
        TableName: required("EVENTS_TABLE"),
        Key: {
          deviceId: existingEvent.deviceId,
          eventTs: existingEvent.eventTs,
        },
        UpdateExpression:
          "SET species = :sp, speciesConfidence = :sc, classifiedAt = :ca, allBirdLabels = :abl",
        ExpressionAttributeValues: {
          ":sp": species,
          ":sc": speciesConfidence,
          ":ca": new Date().toISOString(),
          ":abl": allBirdLabels.slice(0, 5), // top 5 guesses
        },
      })
    );

    return ok({
      eventId,
      species,
      speciesConfidence,
      allBirdLabels: allBirdLabels.slice(0, 5),
      correlationId: reqId,
    });
  } catch (err) {
    console.error("classifyBird error:", err);
    return internalError(err.message, reqId);
  }
};
