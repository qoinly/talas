// The legacy tests object and postman.* globals.
var data = JSON.parse(responseBody);
tests["Status code is 200"] = responseCode.code === 200;
tests["Response time is less than 500ms"] = responseTime < 500;
tests["Body has id"] = data.hasOwnProperty("id");
tests["Content-Type is present"] = postman.getResponseHeader("Content-Type") !== undefined;
postman.setEnvironmentVariable("legacyId", data.id);
if (data.user && data.user.roles.indexOf("admin") > -1) {
    postman.setGlobalVariable("isAdmin", "true");
}
