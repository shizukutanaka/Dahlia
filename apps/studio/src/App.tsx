import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import {
  api,
  baseName,
  fileUrl,
  pickFolder,
  type Asset,
  type Identity,
  type IdentityDetail,
  type JobProgress,
  type ProcessingFailure,
  type Project,
} from "./api";
import { LOCALE_NAMES, LOCALES, useI18n } from "./i18n";

const Space3D = lazy(() => import("./Space3D"));
const FaceMesh3D = lazy(() => import("./FaceMesh3D"));
import "./App.css";

type View =
  | { kind: "projects" }
  | { kind: "project"; project: Project }
  | { kind: "identity"; project: Project; identityId: number }
  | { kind: "space"; project: Project };

function App() {
  const { t } = useI18n();
  const [view, setView] = useState<View>({ kind: "projects" });
  const [dbPath, setDbPath] = useState<string>("");
  const [appVersion, setAppVersion] = useState<string>("");
  const [logPath, setLogPath] = useState<string | null>(null);
  const [error, setError] = useState<string>("");
  const [notice, setNotice] = useState<string>("");

  useEffect(() => {
    api
      .dbStatus()
      .then((s) => {
        setDbPath(s.db_path);
        setAppVersion(s.app_version);
        setLogPath(s.log_path);
        if (s.notice) setNotice(s.notice);
      })
      .catch((e) => setError(t("app.dbConnectError", { error: String(e) })));
  }, [t]);

  return (
    <div className="app">
      <header>
        <h1 onClick={() => setView({ kind: "projects" })}>🌸 Dahlia</h1>
        <span className="subtitle">{t("app.subtitle")}</span>
        <LanguageSelect />
      </header>
      {error && <div className="error">{error}</div>}
      {notice && <div className="ok">{notice}</div>}
      {view.kind === "projects" && (
        <ProjectList onOpen={(p) => setView({ kind: "project", project: p })} />
      )}
      {view.kind === "project" && (
        <ProjectView
          project={view.project}
          onBack={() => setView({ kind: "projects" })}
          onOpenIdentity={(id) =>
            setView({ kind: "identity", project: view.project, identityId: id })
          }
          onOpenSpace={() => setView({ kind: "space", project: view.project })}
        />
      )}
      {view.kind === "space" && (
        <Suspense fallback={<p className="hint">{t("app.loadingSpace")}</p>}>
          <Space3D
            project={view.project}
            onBack={() => setView({ kind: "project", project: view.project })}
          />
        </Suspense>
      )}
      {view.kind === "identity" && (
        <IdentityView
          identityId={view.identityId}
          projectId={view.project.id}
          onBack={() => setView({ kind: "project", project: view.project })}
        />
      )}
      <footer>
        {logPath
          ? t("app.footerWithLog", { version: appVersion, dbPath, logPath })
          : t("app.footerWithoutLog", { version: appVersion, dbPath })}
      </footer>
    </div>
  );
}

function LanguageSelect() {
  const { locale, setLocale, t } = useI18n();
  return (
    <label className="language-select">
      <span>{t("language.label")}</span>
      <select value={locale} onChange={(e) => setLocale(e.target.value as (typeof LOCALES)[number])}>
        {LOCALES.map((l) => (
          <option key={l} value={l}>
            {LOCALE_NAMES[l]}
          </option>
        ))}
      </select>
    </label>
  );
}

function backendPhaseKey(phase: string | null) {
  switch (phase) {
    case "データを送信中":
      return "job.phaseSendingData" as const;
    case "空間を計算中":
      return "job.phaseComputingSpace" as const;
    case "分類を計算中":
      return "job.phaseComputingClusters" as const;
    case "HEIC変換":
      return "job.phaseHeicConversion" as const;
    default:
      return null;
  }
}

function ProjectList({ onOpen }: { onOpen: (p: Project) => void }) {
  const { t } = useI18n();
  const [projects, setProjects] = useState<Project[]>([]);
  const [name, setName] = useState("");
  const [error, setError] = useState("");

  const load = useCallback(() => {
    api.listProjects().then(setProjects).catch((e) => setError(String(e)));
  }, []);
  useEffect(load, [load]);

  async function create() {
    if (!name.trim()) return;
    try {
      await api.createProject(name.trim());
      setName("");
      load();
    } catch (e) {
      setError(String(e));
    }
  }

  async function remove(p: Project) {
    const ok = window.confirm(
      t("projectList.deleteConfirm", { name: p.name }),
    );
    if (!ok) return;
    try {
      await api.deleteProject(p.id);
      load();
    } catch (e) {
      setError(String(e));
    }
  }

  return (
    <main>
      <h2>{t("projectList.title")}</h2>
      {error && <div className="error">{error}</div>}
      <div className="row">
        <input
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder={t("projectList.newPlaceholder")}
          onKeyDown={(e) => e.key === "Enter" && create()}
        />
        <button onClick={create} disabled={!name.trim()}>
          {t("projectList.create")}
        </button>
      </div>
      {projects.length === 0 && (
        <p className="hint">
          {t("projectList.empty")}
        </p>
      )}
      <div className="cards">
        {projects.map((p) => (
          <div key={p.id} className="card-wrap">
            <button className="card" onClick={() => onOpen(p)}>
              <strong>{p.name}</strong>
              <span className="hint">{p.created_at}</span>
            </button>
            <button
              className="card-del"
              title={t("projectList.deleteTitle")}
              onClick={() => remove(p)}
            >
              {t("projectList.delete")}
            </button>
          </div>
        ))}
      </div>
    </main>
  );
}

function ProjectView({
  project,
  onBack,
  onOpenIdentity,
  onOpenSpace,
}: {
  project: Project;
  onBack: () => void;
  onOpenIdentity: (id: number) => void;
  onOpenSpace: () => void;
}) {
  const { t } = useI18n();
  const stageLabels: Record<ProcessingFailure["stage"], string> = {
    import: t("stage.import"),
    detect: t("stage.detect"),
    embed: t("stage.embed"),
    crop: t("stage.crop"),
  };
  const [assets, setAssets] = useState<Asset[]>([]);
  const [identities, setIdentities] = useState<Identity[]>([]);
  const [faceCounts, setFaceCounts] = useState<Record<number, number>>({});
  const [failures, setFailures] = useState<ProcessingFailure[]>([]);
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState("");
  const [progress, setProgress] = useState<JobProgress | null>(null);
  const [error, setError] = useState("");

  // While a job runs, poll its progress (the backend reports
  // counts through the job hooks) so the user sees how far it is
  // and can stop it.
  useEffect(() => {
    if (!busy) return;
    let alive = true;
    const tick = () => {
      api
        .jobProgress()
        .then((p) => {
          if (alive) setProgress(p);
        })
        .catch(() => {});
    };
    tick();
    const t = setInterval(tick, 300);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [busy]);

  const loadAssets = useCallback(async () => {
    const list = await api.listAssets(project.id);
    setAssets(list);
    const counts: Record<number, number> = {};
    await Promise.all(
      list.map(async (a) => {
        const faces = await api.listFaces(a.id);
        counts[a.id] = faces.length;
      }),
    );
    setFaceCounts(counts);
  }, [project.id]);

  const loadIdentities = useCallback(() => {
    api.listIdentities(project.id).then(setIdentities).catch(() => {});
  }, [project.id]);

  const loadFailures = useCallback(() => {
    api.listFailures(project.id).then(setFailures).catch(() => {});
  }, [project.id]);

  useEffect(() => {
    loadAssets().catch((e) => setError(String(e)));
    loadIdentities();
    loadFailures();
  }, [loadAssets, loadIdentities, loadFailures]);

  async function run<T>(label: string, job: () => Promise<T>, done: (r: T) => string) {
    setBusy(label);
    setError("");
    setStatus("");
    try {
      const r = await job();
      const msg = done(r);
      if (
        r &&
        typeof r === "object" &&
        "cancelled" in r &&
        (r as { cancelled: boolean }).cancelled
      ) {
        setStatus(
          t("job.cancelled"),
        );
      } else {
        setStatus(msg);
      }
    } catch (e) {
      setError(t("job.failed", { label, error: String(e) }));
    } finally {
      setBusy("");
      setProgress(null);
      loadFailures();
    }
  }

  async function removeAsset(a: Asset) {
    const ok = window.confirm(
      t("project.unregisterConfirm", { name: baseName(a.path) }),
    );
    if (!ok) return;
    try {
      await api.removeAsset(a.id);
      loadAssets();
      loadIdentities();
      loadFailures();
    } catch (e) {
      setError(String(e));
    }
  }

  function retryStage(stage: ProcessingFailure["stage"]) {
    if (stage === "detect") {
      run(t("job.detect"), () => api.detectFaces(project.id), (r) => {
        loadAssets();
        return t("project.detectDone", {
          imagesProcessed: r.images_processed,
          facesFound: r.faces_found,
          failed: r.failed,
        });
      });
    } else if (stage === "crop") {
      // Crops are only regenerated together with detection, and the
      // normal run skips processed photos — so retrying a crop means
      // re-detecting that photo (the full re-detect covers it).
      run(t("job.redetect"), () => api.redetectFaces(project.id), (r) => {
        loadAssets();
        return t("project.redetectDone", {
          imagesProcessed: r.images_processed,
          facesFound: r.faces_found,
          failed: r.failed,
        });
      });
    } else if (stage === "embed") {
      run(
        t("job.embed"),
        () => api.generateEmbeddings(project.id),
        (r) => t("project.embedDone", { embedded: r.embedded, failed: r.failed }),
      );
    } else {
      importFolder();
    }
  }

  async function importFolder() {
    const folder = await pickFolder();
    if (!folder) return;
    await run(t("job.import"), () => api.importFolder(project.id, folder), (r) => {
      loadAssets();
      return t("project.importDone", {
        added: r.added,
        alreadyPresent: r.already_present,
        failed: r.failed,
      });
    });
  }

  return (
    <main>
      <button className="link" onClick={onBack}>
        {t("project.backToProjects")}
      </button>
      <h2>{project.name}</h2>
      {error && <div className="error">{error}</div>}
      {status && <div className="ok">{status}</div>}

      <section>
        <h3>{t("project.photosTitle", { count: assets.length })}</h3>
        <div className="row">
          <button onClick={importFolder} disabled={!!busy}>
            {t("project.addFolder")}
          </button>
          <button
            onClick={() =>
              run(t("job.detect"), () => api.detectFaces(project.id), (r) => {
                loadAssets();
                const skipped =
                  r.skipped > 0 ? t("project.detectSkipped", { count: r.skipped }) : "";
                return `${t("project.detectDone", {
                  imagesProcessed: r.images_processed,
                  facesFound: r.faces_found,
                  failed: r.failed,
                })}${skipped}`;
              })
            }
            disabled={!!busy || assets.length === 0}
          >
            {t("project.detectFaces")}
          </button>
          <button
            onClick={() => {
              const ok = window.confirm(
                t("project.redetectConfirm"),
              );
              if (!ok) return;
              run(t("job.redetect"), () => api.redetectFaces(project.id), (r) => {
                loadAssets();
                return t("project.redetectDone", {
                  imagesProcessed: r.images_processed,
                  facesFound: r.faces_found,
                  failed: r.failed,
                });
              });
            }}
            disabled={!!busy || assets.length === 0}
          >
            {t("project.redetectAll")}
          </button>
          <button
            onClick={() =>
              run(t("job.embed"), () => api.generateEmbeddings(project.id), (r) => {
                const skipped =
                  r.skipped > 0 ? t("project.embedSkipped", { count: r.skipped }) : "";
                return `${t("project.embedDone", { embedded: r.embedded, failed: r.failed })}${skipped}`;
              })
            }
            disabled={!!busy || assets.length === 0}
          >
            {t("project.generateEmbeddings")}
          </button>
          <button
            onClick={() =>
              run(t("job.cluster"), () => api.clusterIdentities(project.id), (r) => {
                loadIdentities();
                const carried =
                  r.names_carried_over > 0
                    ? t("project.clusterNamesCarriedOver", { count: r.names_carried_over })
                    : "";
                return `${t("project.clusterDone", { identities: r.identities })}${carried}`;
              })
            }
            disabled={!!busy || assets.length === 0}
          >
            {t("project.clusterIdentities")}
          </button>
          {busy && (
            <span className="job-progress">
              {progress && progress.total > 0 ? (
                <>
                  <progress max={progress.total} value={progress.done} />
                  <span className="hint">
                    {progress.phase
                      ? t("job.progressPrefix", {
                          phase: backendPhaseKey(progress.phase)
                            ? t(backendPhaseKey(progress.phase)!)
                            : progress.phase,
                        })
                      : ""}
                    {progress.done} / {progress.total}
                  </span>
                </>
              ) : (
                <span className="hint">{t("job.waiting", { label: busy })}</span>
              )}
              <button className="mini" onClick={() => api.cancelJob()}>
                {t("job.cancel")}
              </button>
            </span>
          )}
        </div>
        {assets.length === 0 ? (
          <p className="hint">{t("project.noPhotos")}</p>
        ) : (
          <div className="grid">
            {assets.map((a) => (
              <figure key={a.id} className="thumb">
                <img src={fileUrl(a.thumbnail ?? a.path)} alt={baseName(a.path)} loading="lazy" />
                <figcaption>
                  {baseName(a.path)}
                  {faceCounts[a.id] ? (
                    <span className="badge">{t("project.faceBadge", { count: faceCounts[a.id] })}</span>
                  ) : null}
                  <button
                    className="mini"
                    title={t("project.unregisterTitle")}
                    onClick={() => removeAsset(a)}
                  >
                    {t("project.unregister")}
                  </button>
                </figcaption>
              </figure>
            ))}
          </div>
        )}
      </section>

      {failures.length > 0 && (
        <section>
          <h3>{t("failures.title", { count: failures.length })}</h3>
          <p className="hint">
            {t("failures.description")}
          </p>
          <ul className="fail-list">
            {failures.map((f) => (
              <li key={f.id}>
                <span className="badge">{stageLabels[f.stage]}</span> {baseName(f.target)}
                <span className="hint"> — {f.message}</span>
              </li>
            ))}
          </ul>
          <div className="row">
            {[...new Set(failures.map((f) => f.stage))].map((stage) => (
              <button key={stage} onClick={() => retryStage(stage)} disabled={!!busy}>
                {t("failures.retryStage", { stage: stageLabels[stage] })}
              </button>
            ))}
            <button
              onClick={async () => {
                await api.clearFailures(project.id);
                loadFailures();
              }}
              disabled={!!busy}
            >
              {t("failures.clear")}
            </button>
          </div>
        </section>
      )}

      <section>
        <h3>
          {t("identities.title", { count: identities.length })}
          {identities.length > 0 && (
            <button className="s3-open" onClick={onOpenSpace} style={{ marginLeft: 12 }}>
              {t("identities.openSpace")}
            </button>
          )}
        </h3>
        {identities.length === 0 ? (
          <p className="hint">
            {t("identities.empty")}
          </p>
        ) : (
          <div className="cards">
            {identities.map((i) => (
              <button key={i.id} className="card" onClick={() => onOpenIdentity(i.id)}>
                <strong>{i.name}</strong>
                <span className="hint">
                  {t("identities.summary", {
                    faceCount: i.face_count,
                    score: i.quality_score.toFixed(2),
                  })}
                </span>
              </button>
            ))}
          </div>
        )}
      </section>
    </main>
  );
}

function IdentityView({
  identityId,
  projectId,
  onBack,
}: {
  identityId: number;
  projectId: number;
  onBack: () => void;
}) {
  const { t } = useI18n();
  const [detail, setDetail] = useState<IdentityDetail | null>(null);
  const [showMesh, setShowMesh] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState("");
  const [others, setOthers] = useState<Identity[]>([]);
  const [mergeTarget, setMergeTarget] = useState("");
  const [moveTargets, setMoveTargets] = useState<Record<number, string>>({});

  const load = useCallback(() => {
    api
      .identityDetail(identityId)
      .then((d) => {
        setDetail(d);
        setName(d.identity.name);
      })
      .catch((e) => setError(String(e)));
    api
      .listIdentities(projectId)
      .then((list) => setOthers(list.filter((i) => i.id !== identityId)))
      .catch(() => {});
  }, [identityId, projectId]);
  useEffect(load, [load]);

  async function rename() {
    if (!name.trim()) return;
    try {
      await api.renameIdentity(identityId, name.trim());
      load();
    } catch (e) {
      setError(String(e));
    }
  }

  async function merge() {
    if (!mergeTarget || !detail) return;
    const target = others.find((i) => i.id === Number(mergeTarget));
    const ok = window.confirm(
      t("identity.mergeConfirm", {
        source: detail.identity.name,
        target: target?.name ?? "",
      }),
    );
    if (!ok) return;
    try {
      await api.mergeIdentities(Number(mergeTarget), identityId);
      onBack();
    } catch (e) {
      setError(String(e));
    }
  }

  async function moveFace(faceId: number) {
    const target = moveTargets[faceId];
    if (!target) return;
    try {
      await api.moveFaceToIdentity(faceId, Number(target));
      load();
    } catch (e) {
      setError(String(e));
    }
  }

  if (!detail) {
    return <main>{error ? <div className="error">{error}</div> : <p>{t("identity.loading")}</p>}</main>;
  }
  return (
    <main>
      <button className="link" onClick={onBack}>
        {t("identity.backToProject")}
      </button>
      <h2>{detail.identity.name}</h2>
      {error && <div className="error">{error}</div>}
      <div className="row">
        <input value={name} onChange={(e) => setName(e.target.value)} />
        <button onClick={rename} disabled={!name.trim() || name === detail.identity.name}>
          {t("identity.rename")}
        </button>
        <span className="hint">
          {t("identities.summary", {
            faceCount: detail.identity.face_count,
            score: detail.identity.quality_score.toFixed(2),
          })}
        </span>
      </div>
      {others.length > 0 && (
        <section>
          <h3>{t("identity.organizeTitle")}</h3>
          <div className="row">
            <span className="hint">{t("identity.mergeHint")}</span>
            <select value={mergeTarget} onChange={(e) => setMergeTarget(e.target.value)}>
              <option value="">{t("identity.mergePlaceholder")}</option>
              {others.map((o) => (
                <option key={o.id} value={o.id}>
                  {t("identity.mergeOption", { name: o.name, faceCount: o.face_count })}
                </option>
              ))}
            </select>
            <button onClick={merge} disabled={!mergeTarget}>
              {t("identity.mergeButton")}
            </button>
          </div>
          <p className="hint">
            {t("identity.moveHint")}
          </p>
        </section>
      )}
      <section>
        <h3>
          {t("identity.previewTitle")}
          <button onClick={() => setShowMesh(!showMesh)} style={{ marginLeft: 12 }}>
            {showMesh ? t("identity.close") : t("identity.view3d")}
          </button>
        </h3>
        {showMesh && (
          <Suspense fallback={<p className="hint">{t("identity.loadingPreview")}</p>}>
            <FaceMesh3D identityId={identityId} />
          </Suspense>
        )}
      </section>
      <div className="grid">
        {detail.faces.map(({ face, crop_path, asset_path }) => (
          <figure key={face.id} className="thumb">
            <img src={fileUrl(crop_path)} alt={baseName(asset_path)} loading="lazy" />
            <figcaption>{baseName(asset_path)}</figcaption>
            {others.length > 0 && (
              <div className="face-move">
                <select
                  value={moveTargets[face.id] ?? ""}
                  onChange={(e) =>
                    setMoveTargets((m) => ({ ...m, [face.id]: e.target.value }))
                  }
                >
                  <option value="">{t("identity.movePlaceholder")}</option>
                  {others.map((o) => (
                    <option key={o.id} value={o.id}>
                      {o.name}
                    </option>
                  ))}
                </select>
                <button
                  className="mini"
                  onClick={() => moveFace(face.id)}
                  disabled={!moveTargets[face.id]}
                >
                  {t("identity.move")}
                </button>
              </div>
            )}
          </figure>
        ))}
      </div>
    </main>
  );
}

export default App;
