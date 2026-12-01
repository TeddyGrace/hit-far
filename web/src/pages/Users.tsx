import { useUi } from "../components/ui";
import { FormEvent, useCallback, useEffect, useState } from "react";
import { api, CreatedInvite, InviteInfo, Me, UserInfo } from "../api";

// Admin-only: invite golfers, add them directly, reset passwords, remove users. There is no open
// sign-up: a new golfer joins with a one-use invite link from here.
export default function Users({ me }: { me: Me }) {
  const ui = useUi();
  const [users, setUsers] = useState<UserInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [isAdmin, setIsAdmin] = useState(false);
  const [busy, setBusy] = useState(false);

  const [invites, setInvites] = useState<InviteInfo[]>([]);
  const [created, setCreated] = useState<CreatedInvite | null>(null);

  const load = useCallback(() => {
    api.listUsers().then(setUsers, (e) => setError((e as Error).message));
    api.listInvites().then(setInvites, () => {});
  }, []);
  useEffect(load, [load]);

  async function run(action: () => Promise<unknown>, done: string) {
    setError(null);
    setNotice(null);
    try {
      await action();
      setNotice(done);
      load();
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    }
  }

  async function create(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    const name = username.trim().toLowerCase();
    const ok = await run(
      () => api.createUser({ username: name, password, is_admin: isAdmin }),
      `Added ${name}. They can sign in with that username and password now.`,
    );
    if (ok) {
      setUsername("");
      setPassword("");
      setIsAdmin(false);
    }
    setBusy(false);
  }

  function resetPassword(u: UserInfo) {
    const pw = window.prompt(`New password for ${u.username} (at least 8 characters):`);
    if (pw) run(() => api.updateUser(u.id, { password: pw }), `Password for ${u.username} changed.`);
  }

  function toggleAdmin(u: UserInfo) {
    run(
      () => api.updateUser(u.id, { is_admin: !u.is_admin }),
      u.is_admin ? `${u.username} is no longer an admin.` : `${u.username} is now an admin.`,
    );
  }

  const inviteUrl = (i: CreatedInvite) => `${window.location.origin}/join#${i.token}`;

  async function makeInvite() {
    setError(null);
    setNotice(null);
    try {
      setCreated(await api.createInvite());
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  }

  async function copyInvite(i: CreatedInvite) {
    try {
      await navigator.clipboard.writeText(inviteUrl(i));
      ui.toast("Invite link copied");
    } catch {
      ui.toast("Couldn't copy; select the link and copy it", "error");
    }
  }

  async function revoke(i: InviteInfo) {
    if (await ui.confirm({ title: "Revoke this invite?", body: "The link stops working.", confirmLabel: "Revoke", danger: true })) {
      if (created?.id === i.id) setCreated(null);
      run(() => api.revokeInvite(i.id), "Invite revoked.");
    }
  }

  async function remove(u: UserInfo) {
    if (await ui.confirm({ title: `Delete ${u.username}?`, body: "This can't be undone.", confirmLabel: "Delete", danger: true }))
      run(() => api.deleteUser(u.id), `Deleted ${u.username}.`);
  }

  return (
    <div>
      <h1>Users</h1>
      <section className="card invites">
        <h2>Invite a golfer</h2>
        <p className="small muted">
          Makes a link that works once, for 7 days. Your friend opens it, picks a username and password, and gets their
          own private swings. Send it to them yourself; anyone with the link can use it.
        </p>
        <div className="controls">
          <button onClick={makeInvite}>Create invite link</button>
        </div>
        {created && (
          <div className="invite-link">
            <input readOnly value={inviteUrl(created)} onFocus={(e) => e.currentTarget.select()} aria-label="Invite link" />
            <button onClick={() => copyInvite(created)}>Copy</button>
          </div>
        )}
        {invites.length > 0 && (
          <div className="table-wrap"><table className="table stack">
            <thead>
              <tr>
                <th>Created</th>
                <th>Status</th>
                <th>Expires</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {invites.map((i) => (
                <tr key={i.id}>
                  <td className="stack-title">{new Date(i.created_at).toLocaleDateString()}{i.created_by && <span className="muted"> by {i.created_by}</span>}</td>
                  <td data-label="Status">
                    {i.status === "open" && <span className="chip busy">open</span>}
                    {i.status === "used" && <span className="chip ok">joined as {i.used_by ?? "a removed user"}</span>}
                    {i.status === "expired" && <span className="muted">expired</span>}
                  </td>
                  <td data-label="Expires">{i.status === "used" ? "" : new Date(i.expires_at).toLocaleDateString()}</td>
                  <td className="actions">
                    {i.status === "open" && (
                      <button className="link danger" onClick={() => revoke(i)}>Revoke</button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table></div>
        )}
      </section>

      <h2>Add a user directly</h2>
      <form className="card row-form" onSubmit={create}>
        <label className="grow">
          Username
          <input autoCapitalize="none" autoComplete="off" value={username} placeholder="e.g. alex"
            onChange={(e) => setUsername(e.target.value)} />
        </label>
        <label className="grow">
          Password
          <input type="text" autoComplete="new-password" value={password} placeholder="at least 8 characters"
            onChange={(e) => setPassword(e.target.value)} />
        </label>
        <label className="inline">
          <input type="checkbox" checked={isAdmin} onChange={(e) => setIsAdmin(e.target.checked)} />
          Admin (can manage users)
        </label>
        <button type="submit" disabled={busy || !username.trim() || password.length < 8}>
          {busy ? "Adding…" : "Add user"}
        </button>
      </form>
      {error && <p className="error">{error}</p>}
      {notice && <p className="muted">{notice}</p>}
      {users === null ? (
        <p className="muted">Loading…</p>
      ) : (
        <div className="table-wrap"><table className="table stack">
          <thead>
            <tr>
              <th>Username</th>
              <th>Role</th>
              <th>Hand</th>
              <th>Sessions</th>
              <th>Created</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {users.map((u) => {
              const self = u.username === me.username;
              return (
                <tr key={u.id}>
                  <td className="stack-title">
                    {u.username}
                    {self && <span className="muted"> (you)</span>}
                  </td>
                  <td data-label="Role">{u.is_admin ? <span className="chip ok">admin</span> : <span className="muted">golfer</span>}</td>
                  <td data-label="Hand">{u.handedness ?? <span className="muted">default</span>}</td>
                  <td className="num" data-label="Sessions">{u.num_sessions}</td>
                  <td data-label="Created">{new Date(u.created_at).toLocaleDateString()}</td>
                  <td className="actions">
                    <button className="link" onClick={() => resetPassword(u)}>
                      Reset password
                    </button>
                    {!self && (
                      <>
                        <button className="link" onClick={() => toggleAdmin(u)}>
                          {u.is_admin ? "Remove admin" : "Make admin"}
                        </button>
                        <button className="link danger" onClick={() => remove(u)}
                          disabled={u.num_sessions > 0}
                          title={u.num_sessions > 0 ? "Delete their sessions first" : undefined}>
                          Delete
                        </button>
                      </>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table></div>
      )}
    </div>
  );
}
