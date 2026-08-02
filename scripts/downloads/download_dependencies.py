#!/usr/bin/env python3
"""
Dynamic Downloader for SourceAFIS Java libraries and portable Java 17 JRE from Maven Central and Adoptium.
"""

import os
import sys
import zipfile
import urllib.request
import logging
import subprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Target directory for JARs and JRE
LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "java_libs")
os.makedirs(LIB_DIR, exist_ok=True)

# Central dependencies needed for SourceAFIS 3.18.0 and all transitive dependencies
DEPENDENCIES = [
    {
        "group": "com.machinezoo.sourceafis",
        "artifact": "sourceafis",
        "version": "3.18.0",
        "filename": "sourceafis-3.18.0.jar"
    },
    {
        "group": "com.machinezoo.stagean",
        "artifact": "stagean",
        "version": "1.3.0",
        "filename": "stagean-1.3.0.jar"
    },
    {
        "group": "com.machinezoo.closeablescope",
        "artifact": "closeablescope",
        "version": "1.0.0",
        "filename": "closeablescope-1.0.0.jar"
    },
    {
        "group": "com.machinezoo.noexception",
        "artifact": "noexception",
        "version": "1.9.0",
        "filename": "noexception-1.9.0.jar"
    },
    {
        "group": "com.machinezoo.fingerprintio",
        "artifact": "fingerprintio",
        "version": "1.3.0",
        "filename": "fingerprintio-1.3.0.jar"
    },
    {
        "group": "it.unimi.dsi",
        "artifact": "fastutil",
        "version": "8.5.6",
        "filename": "fastutil-8.5.6.jar"
    },
    {
        "group": "commons-io",
        "artifact": "commons-io",
        "version": "2.11.0",
        "filename": "commons-io-2.11.0.jar"
    },
    {
        "group": "com.google.code.gson",
        "artifact": "gson",
        "version": "2.10.1",
        "filename": "gson-2.10.1.jar"
    },
    {
        "group": "com.fasterxml.jackson.core",
        "artifact": "jackson-databind",
        "version": "2.14.2",
        "filename": "jackson-databind-2.14.2.jar"
    },
    {
        "group": "com.fasterxml.jackson.core",
        "artifact": "jackson-core",
        "version": "2.14.2",
        "filename": "jackson-core-2.14.2.jar"
    },
    {
        "group": "com.fasterxml.jackson.core",
        "artifact": "jackson-annotations",
        "version": "2.14.2",
        "filename": "jackson-annotations-2.14.2.jar"
    },
    {
        "group": "com.fasterxml.jackson.dataformat",
        "artifact": "jackson-dataformat-cbor",
        "version": "2.14.2",
        "filename": "jackson-dataformat-cbor-2.14.2.jar"
    },
    {
        "group": "com.github.mhshams",
        "artifact": "jnbis",
        "version": "2.1.1",
        "filename": "jnbis-2.1.1.jar"
    },
    {
        "group": "org.slf4j",
        "artifact": "slf4j-api",
        "version": "1.7.36",
        "filename": "slf4j-api-1.7.36.jar"
    },
    {
        "group": "org.slf4j",
        "artifact": "slf4j-simple",
        "version": "1.7.36",
        "filename": "slf4j-simple-1.7.36.jar"
    }
]

def check_java_version():
    """Returns True if default java version is >= 9, False otherwise."""
    try:
        res = subprocess.run(["java", "-version"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        # java -version outputs to stderr
        output = res.stderr
        if "version" in output:
            # e.g. java version "1.8.0_401" or openjdk version "11.0.2"
            parts = output.splitlines()[0].split("\"")[1].split(".")
            if parts[0] == "1":
                version = int(parts[1])  # e.g., 1.8 -> 8
            else:
                version = int(parts[0])  # e.g., 11 -> 11
            logger.info(f"System default Java version: {version}")
            return version >= 9
    except Exception as e:
        logger.warning(f"Could not check system Java version: {e}")
    return False

def download_file(url, dest_path):
    logger.info(f"Downloading {url} -> {dest_path}")
    try:
        # Define user-agent to prevent API blocks
        req = urllib.request.Request(
            url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        )
        with urllib.request.urlopen(req) as response, open(dest_path, 'wb') as out_file:
            out_file.write(response.read())
        logger.info(f"Successfully downloaded {os.path.basename(dest_path)}")
        return True
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        return False

def download_portable_jre():
    """Downloads and extracts a portable Java 17 JRE for Windows x64."""
    jre_dir = os.path.join(LIB_DIR, "jre-17")
    if os.path.exists(jre_dir) and any(os.listdir(jre_dir)):
        logger.info("Portable Java 17 JRE already exists, skipping.")
        return True

    logger.info("Java version too old or not found. Preparing to download portable Java 17 JRE from Adoptium...")
    url = "https://api.adoptium.net/v3/binary/latest/17/ga/windows/x64/jre/hotspot/normal/eclipse"
    zip_path = os.path.join(LIB_DIR, "jre17.zip")
    
    if not download_file(url, zip_path):
        logger.error("Failed to download portable Java 17 JRE zip file.")
        return False

    # Extract zip file
    logger.info(f"Extracting JRE zip: {zip_path} -> {jre_dir}")
    try:
        os.makedirs(jre_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(jre_dir)
        logger.info("Successfully extracted JRE.")
        
        # Cleanup zip file
        os.remove(zip_path)
        return True
    except Exception as e:
        logger.error(f"Failed to extract JRE zip: {e}")
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return False

def main():
    success = True
    # 1. Download JARs
    for dep in DEPENDENCIES:
        group_path = dep["group"].replace(".", "/")
        url = f"https://repo1.maven.org/maven2/{group_path}/{dep['artifact']}/{dep['version']}/{dep['filename']}"
        dest_path = os.path.join(LIB_DIR, dep["filename"])
        
        if os.path.exists(dest_path):
            logger.info(f"{dep['filename']} already exists, skipping.")
        else:
            if not download_file(url, dest_path):
                success = False
                
    # 2. Check Java version and download JRE if needed
    if not check_java_version():
        if not download_portable_jre():
            success = False
            
    if success:
        logger.info("All dependencies and JRE successfully resolved.")
    else:
        logger.warning("Some components failed to download. Please check the logs.")

if __name__ == "__main__":
    main()
