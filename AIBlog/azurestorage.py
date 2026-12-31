from azure.storage.blob import BlobServiceClient, ContentSettings, BlobClient, ContainerClient
from azure.data.tables import TableServiceClient, TableEntity
from azure.data.tables import UpdateMode
from utils import get_flat_date_hour, get_flat_date_full
from io import BytesIO
from dotenv import load_dotenv
import requests
import os
import uuid
from urllib.parse import urlparse

load_dotenv()
# Configuration
connection_string = os.getenv('connection_string')
container_name = os.getenv('aiblog_blob_name')
table_name = os.getenv('aiblog_table_name') 

if connection_string:
    service_client = TableServiceClient.from_connection_string(conn_str=connection_string)
    table_client = service_client.get_table_client(table_name)
    blob_service_client = BlobServiceClient.from_connection_string(connection_string)
    container_client = blob_service_client.get_container_client(container_name)
else:
    service_client = None
    table_client = None
    blob_service_client = None
    container_client = None
    print("WARNING: AIBlog Azure connection_string not set — storage functions will fail at call time")

MAX_TABLE_PROPERTY_CHARS = 32000


# Photo names carry a random id and are never reused, so any copy can be kept for good.
PNG_SETTINGS = ContentSettings(content_type="image/png",
                               cache_control="public, max-age=31536000, immutable")


def _ensure_container(client):
    try:
        client.create_container()
    except Exception:
        # Container already exists (or we lack permissions); safe to proceed.
        pass


def _get_blob_client(identifier: str):
    """Return a BlobClient for either a blob name or a full blob URL."""
    if identifier.startswith("https://") or identifier.startswith("http://"):
        parsed = urlparse(identifier)
        path = parsed.path.lstrip("/")
        if "/" not in path:
            raise ValueError("Blob URL missing container/blob segments")
        container, blob_name = path.split("/", 1)
        return blob_service_client.get_blob_client(container=container, blob=blob_name)
    return container_client.get_blob_client(identifier)


def upload_html_to_blob(html_content: str) -> str:
    """Upload large HTML payloads to blob storage and return the blob name."""
    _ensure_container(container_client)
    blob_name = f"{get_flat_date_full()}_{uuid.uuid4()}.html"
    blob_client = container_client.get_blob_client(blob_name)
    blob_client.upload_blob(html_content.encode("utf-8"), overwrite=True)
    return blob_name


def download_html_from_blob(identifier: str) -> str:
    """Download HTML payload from blob storage."""
    blob_client = _get_blob_client(identifier)
    downloader = blob_client.download_blob()
    return downloader.readall().decode("utf-8")


def _should_offload_to_blob(html_content: str) -> bool:
    if not html_content:
        return False
    return len(html_content) > MAX_TABLE_PROPERTY_CHARS


def _attach_html_payload(entity: dict, html_content: str) -> dict:
    """Populate entity with HTML data, offloading to blob storage if needed."""
    try:
        if _should_offload_to_blob(html_content):
            blob_name = upload_html_to_blob(html_content)
            entity["html_content"] = ""
            entity["html_blob_name"] = blob_name
        else:
            entity["html_content"] = html_content or ""
            entity["html_blob_name"] = ""
    except Exception as blob_error:
        print(f"Error uploading HTML to blob, falling back to inline storage: {blob_error}")
        trimmed_html = (html_content or "")[:MAX_TABLE_PROPERTY_CHARS]
        entity["html_content"] = trimmed_html
        entity["html_blob_name"] = ""
    return entity


def _hydrate_html_content(entity: dict) -> dict:
    blob_name = entity.get("html_blob_name")
    if blob_name:
        try:
            entity["html_content"] = download_html_from_blob(blob_name)
        except Exception as e:
            print(f"Error downloading HTML blob '{blob_name}': {e}")
    return entity

def save_photo_to_blob(photo_url):
    """
    Downloads a photo from the given URL and uploads it to Azure Blob Storage.

    :param photo_url: URL of the photo to download.
    :param connection_string: Azure Blob Storage connection string.
    :param container_name: Name of the Azure Blob Storage container.
    :param blob_name: Name for the blob to save the photo as.
    :return: URL of the saved blob.
    """
    # Download the image
    response = requests.get(photo_url)
    response.raise_for_status()  # Raise an exception for HTTP errors

    try:
        container_client.create_container()
    except Exception as e:
        # Container already exists, or other error
        pass

    # Upload the image to Blob Storage
    blob_name = blob_name = f"{get_flat_date_full()}_{uuid.uuid4()}.png"
    blob_client = container_client.get_blob_client(blob_name)
    blob_client.upload_blob(BytesIO(response.content), overwrite=True, content_settings=PNG_SETTINGS)

    # Construct the blob URL
    blob_url = blob_client.url

    return blob_url

def upload_image_bytes_to_blob(image_bytes):
    """
    Uploads image bytes to Azure Blob Storage.

    :param image_bytes: Bytes of the image (e.g., from base64 decoding).
    :param container_client: An instance of azure.storage.blob.ContainerClient.
    :return: URL of the saved blob.
    """
    try:
        container_client.create_container()
    except Exception:
        # Container likely already exists
        pass

    # Generate a unique blob name
    blob_name = f"{get_flat_date_full()}_{uuid.uuid4()}.png"
    
    # Upload image
    blob_client = container_client.get_blob_client(blob_name)
    blob_client.upload_blob(BytesIO(image_bytes), overwrite=True, content_settings=PNG_SETTINGS)

    return blob_client.url

def insert_history(rowkey, html_content):
    # Define the entity (row) to insert
    entity = {
        "PartitionKey": "getimagetool",  # Logical grouping for entities
        "RowKey": rowkey,                # Unique identifier within the partition
    }
    _attach_html_payload(entity, html_content)
    # Insert the entity
    try:
        table_client.create_entity(entity=entity)
        print("Row inserted successfully!")
    except Exception as e:
        print(f"Error inserting row: {e}")

def upsert_history(rowkey, html_content):
    # Define the entity (row) to insert
    entity = {
        "PartitionKey": "getimagetool",  # Logical grouping for entities
        "RowKey": rowkey,                # Unique identifier within the partition
    }
    _attach_html_payload(entity, html_content)
    # Insert the entity
    try:
        table_client.upsert_entity(entity=entity, mode=UpdateMode.MERGE)
        print("Row upserted successfully!")
    except Exception as e:
        print(f"Error inserting row: {e}")

def insert_title(rowkey, title):
    # Define the entity (row) to insert
    entity = {
        "PartitionKey": "getimagetool",  # Logical grouping for entities
        "RowKey": rowkey,                # Unique identifier within the partition
        "title": title
    }
    # Insert the entity
    try:
        table_client.create_entity(entity=entity)
        print("Row inserted successfully!")
    except Exception as e:
        print(f"Error inserting row: {e}")

def upsert_title(rowkey, title):
    # Define the entity (row) to insert
    entity = {
        "PartitionKey": "getimagetool",  # Logical grouping for entities
        "RowKey": rowkey,                # Unique identifier within the partition
        "title": title
    }
    # Insert the entity
    try:
        table_client.upsert_entity(entity=entity, mode=UpdateMode.MERGE)
        print("Row upserted successfully!")
    except Exception as e:
        print(f"Error inserting row: {e}")


def list_edition_keys():
    """Every RowKey that actually holds a post, ascending.

    The archive is not dense — whenever the app was down for a day, that day simply has no
    row — so the reader's ◀/▶ navigation has to step over the days that exist instead of
    over the calendar. `html_blob_name` is the availability marker: `_attach_html_payload`
    always writes it (inline or offloaded), while a row created by `upsert_title` alone —
    a generation that named its post and then failed — never gets it. Selecting only these
    two properties keeps this a cheap query; the HTML itself is never fetched here."""
    try:
        entities = table_client.query_entities(
            query_filter="PartitionKey eq 'getimagetool'",
            select=["RowKey", "html_blob_name"],
            results_per_page=1000,
        )
        return sorted(
            e["RowKey"] for e in entities
            if e.get("RowKey") and "html_blob_name" in e
        )
    except Exception as e:
        print(f"Error listing AIBlog edition keys: {e}")
        return []


def recent_posts(n=60):
    """The newest `n` posts as {title, source}, newest first. Only those two columns are read.

    This replaces a function that sorted ascending and took the first n, so the writer was told
    to avoid the oldest posts in the archive and never saw what it had written last week."""
    try:
        rows = list(table_client.query_entities(
            query_filter="PartitionKey eq 'getimagetool'",
            select=["RowKey", "title", "source"], results_per_page=1000))
    except Exception as e:
        print(f"Error retrieving recent posts: {e}")
        return []
    rows.sort(key=lambda r: r["RowKey"], reverse=True)
    return [{"title": r["title"], "source": r.get("source") or ""} for r in rows if r.get("title")][:n]


def save_source(rowkey, source):
    """Remember which paper the day's post is about, so it is never picked twice."""
    try:
        table_client.upsert_entity(entity={"PartitionKey": "getimagetool", "RowKey": rowkey, "source": source},
                                   mode=UpdateMode.MERGE)
    except Exception as e:
        print(f"Error saving the source: {e}")


def get_row(rowkey):
    try:
        # Retrieve the entity (row) using the PartitionKey and RowKey
        entity = table_client.get_entity(partition_key="getimagetool", row_key=rowkey)
        entity = _hydrate_html_content(entity)
        print(f"Row retrieved: {rowkey}")
        return entity
    except Exception as e:
        print(f"Error retrieving row: {e}")
        return None
