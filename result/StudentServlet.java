// Với Servlet:
@WebServlet("/students")
public class StudentServlet extends HttpServlet {
    // cần override doGet/doPost...
}

// Với JAX-RS (REST):
@Path("/students")
public class StudentResource {
    @GET
    public List<Student> getAll() { ... }
    @POST
    public Response create(Student s) { ... }
}