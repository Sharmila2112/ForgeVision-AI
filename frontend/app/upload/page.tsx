import { PageShell } from "@/components/Layout";
import { Notice } from "@/components/Notice";
import { getModels } from "@/lib/api";
import { UploadForm } from "./UploadForm";

export const dynamic = "force-dynamic";

export default async function UploadPage() {
  const models = await getModels();
  return (
    <PageShell
      eyebrow="Inspection workspace"
      title="Run an inspection"
      subtitle="PNG or JPEG, up to 10 MB. The image is validated, stored with its SHA-256, run through the selected models, and saved to the inspection record."
    >
      {models.ok ? (
        <UploadForm models={models.data.items} />
      ) : (
        <Notice title="The model registry cannot be reached" tone="error">{models.message}</Notice>
      )}
    </PageShell>
  );
}
