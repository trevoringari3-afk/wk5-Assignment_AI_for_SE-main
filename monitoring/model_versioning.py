"""
Model versioning system for AI Development Workflow.
"""
import logging
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelVersioning:
    """Handle model versioning and deployment."""

    def __init__(self, models_dir: str = "models", versions_dir: str = "model_versions"):
        self.models_dir = Path(models_dir)
        self.versions_dir = Path(versions_dir)
        self.versions_dir.mkdir(exist_ok=True)

        # Load version registry
        self.registry_path = self.versions_dir / "registry.json"
        self.load_registry()

    def load_registry(self):
        """Load version registry."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path, 'r') as f:
                    self.registry = json.load(f)
                logger.info("Loaded model version registry")
            except Exception as e:
                logger.warning(f"Failed to load registry: {e}")
                self.registry = {}
        else:
            self.registry = {}

    def save_registry(self):
        """Save version registry."""
        try:
            with open(self.registry_path, 'w') as f:
                json.dump(self.registry, f, indent=2)
            logger.info("Saved model version registry")
        except Exception as e:
            logger.error(f"Failed to save registry: {e}")

    def create_version(self, model_name: str, model_path: str, metadata: dict = None):
        """Create a new version of a model."""
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Calculate model hash
        with open(model_path, 'rb') as f:
            model_hash = hashlib.sha256(f.read()).hexdigest()[:16]

        # Create version info
        version_info = {
            "model_name": model_name,
            "version_id": f"{model_name}_v{len(self.registry.get(model_name, [])) + 1}",
            "created_at": datetime.now().isoformat(),
            "model_hash": model_hash,
            "model_path": str(model_path),
            "metadata": metadata or {},
            "status": "active"
        }

        # Copy model to versions directory
        version_dir = self.versions_dir / version_info["version_id"]
        version_dir.mkdir(exist_ok=True)

        versioned_model_path = version_dir / f"{model_name}.pkl"
        shutil.copy2(model_path, versioned_model_path)

        version_info["versioned_path"] = str(versioned_model_path)

        # Update registry
        if model_name not in self.registry:
            self.registry[model_name] = []

        self.registry[model_name].append(version_info)
        self.save_registry()

        logger.info(f"Created version {version_info['version_id']} for model {model_name}")
        return version_info

    def get_latest_version(self, model_name: str):
        """Get the latest version of a model."""
        if model_name not in self.registry or not self.registry[model_name]:
            return None

        # Return the most recent version
        return max(self.registry[model_name], key=lambda x: x["created_at"])

    def get_version_history(self, model_name: str):
        """Get version history for a model."""
        return self.registry.get(model_name, [])

    def promote_version(self, model_name: str, version_id: str, target_path: str):
        """Promote a version to production."""
        # Find the version
        versions = self.registry.get(model_name, [])
        version_info = next((v for v in versions if v["version_id"] == version_id), None)

        if not version_info:
            raise ValueError(f"Version {version_id} not found for model {model_name}")

        # Copy to target path
        target_path = Path(target_path)
        target_path.parent.mkdir(exist_ok=True)
        shutil.copy2(version_info["versioned_path"], target_path)

        # Update status
        version_info["status"] = "promoted"
        version_info["promoted_at"] = datetime.now().isoformat()
        version_info["production_path"] = str(target_path)

        self.save_registry()

        logger.info(f"Promoted version {version_id} to production at {target_path}")
        return version_info

    def compare_versions(self, model_name: str, version_id1: str, version_id2: str):
        """Compare two versions of a model."""
        versions = self.registry.get(model_name, [])
        v1 = next((v for v in versions if v["version_id"] == version_id1), None)
        v2 = next((v for v in versions if v["version_id"] == version_id2), None)

        if not v1 or not v2:
            raise ValueError("One or both versions not found")

        comparison = {
            "version_1": v1["version_id"],
            "version_2": v2["version_id"],
            "created_diff_days": (
                datetime.fromisoformat(v2["created_at"]) -
                datetime.fromisoformat(v1["created_at"])
            ).days,
            "metadata_comparison": {
                "v1_metadata": v1.get("metadata", {}),
                "v2_metadata": v2.get("metadata", {})
            }
        }

        return comparison

    def cleanup_old_versions(self, model_name: str, keep_last: int = 5):
        """Clean up old versions, keeping only the most recent ones."""
        if model_name not in self.registry:
            return

        versions = sorted(
            self.registry[model_name],
            key=lambda x: x["created_at"],
            reverse=True
        )

        # Mark old versions for cleanup
        to_cleanup = versions[keep_last:]

        for version in to_cleanup:
            version["status"] = "archived"

            # Optionally remove files
            version_dir = Path(version["versioned_path"]).parent
            try:
                shutil.rmtree(version_dir)
                logger.info(f"Removed archived version directory: {version_dir}")
            except Exception as e:
                logger.warning(f"Failed to remove version directory {version_dir}: {e}")

        self.save_registry()

    def get_registry_summary(self):
        """Get a summary of the version registry."""
        summary = {}
        for model_name, versions in self.registry.items():
            summary[model_name] = {
                "total_versions": len(versions),
                "latest_version": self.get_latest_version(model_name)["version_id"] if versions else None,
                "active_versions": len([v for v in versions if v.get("status") == "active"])
            }
        return summary


def create_version_report(versions_dir: str = "model_versions", output_path: str = "monitoring/version_report.html"):
    """Create an HTML version report."""
    versioning = ModelVersioning(versions_dir=versions_dir)
    summary = versioning.get_registry_summary()

    html_content = f"""
    <html>
    <head>
        <title>Model Version Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .model-card {{ border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 5px; }}
            .version-item {{ margin: 5px 0; padding: 5px; background: #f9f9f9; }}
            .status-active {{ color: green; }}
            .status-archived {{ color: gray; }}
            h1, h2 {{ color: #333; }}
        </style>
    </head>
    <body>
        <h1>Model Version Report</h1>
        <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    """

    for model_name, info in summary.items():
        html_content += f"""
        <div class='model-card'>
            <h2>{model_name}</h2>
            <div>Total Versions: {info['total_versions']}</div>
            <div>Latest Version: {info['latest_version'] or 'None'}</div>
            <div>Active Versions: {info['active_versions']}</div>
        </div>
        """

        # Show version details
        versions = versioning.get_version_history(model_name)
        for version in versions[-5:]:  # Show last 5 versions
            status_class = f"status-{version.get('status', 'unknown')}"
            html_content += f"""
            <div class='version-item'>
                <strong>{version['version_id']}</strong>
                <span class='{status_class}'>({version.get('status', 'unknown')})</span><br>
                Created: {version['created_at']}<br>
                Hash: {version['model_hash']}
            </div>
            """

    html_content += "</body></html>"

    # Save report
    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html_content)

    logger.info(f"Version report saved to {output_path}")
    return str(output_path)


if __name__ == "__main__":
    # Example usage
    versioning = ModelVersioning()

    # Create versions for existing models
    try:
        versioning.create_version("healthcare", "models/model.pkl", {"description": "Initial healthcare model"})
        versioning.create_version("student", "models/student_model.pkl", {"description": "Initial student model"})
    except Exception as e:
        logger.error(f"Failed to create versions: {e}")

    print("Version registry summary:", versioning.get_registry_summary())

    # Create report
    create_version_report()