<h1 align="center">Fastify</h1>

## Routes

The route methods configure the endpoints of the application.

### Full declaration
<a id="full-declaration"></a>

```js
fastify.route(options)
```

### Routes options
<a id="options"></a>

* `method`: the HTTP method.
* `url`: the path of the URL to match this route.

  ```sh
  # Not a heading: this is a comment inside an indented code fence
  curl localhost:3000/
  ```



### Constraints

#### Version Constraints

<!-- markdownlint-disable -->
Use the `Accept-Version` header.
