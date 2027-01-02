! Says what the units of a Fortran file are, for the program that compiles files one by one. One line for each: module NAME, program NAME,
! submodule ANCESTOR PARENT NAME, procedure NAME, use NAME, binds NAME for a procedure with a name of C and wants NAME for the interface
! of one. Then follow the interfaces of its modules, each behind a line interface NAME.
program describe_file
  use buffers, only: buffer, open_buffer, put_byte_to, put_text
  use messages, only: keeps_file_calls
  use names, only: put_name, enter_text
  use fortran_tokens, only: spelling, token, k_name, k_text
  use front_end, only: open_front_end, read_program
  use omp_directives, only: find_directives
  use module_interfaces, only: open_module_interfaces, write_module_interface
  use expressions, only: is_symbol
  use constant_values, only: next_character
  use tree, only: node, nodes
  use rule_numbers, only: r_module, r_submodule, r_main_program, r_program_stmt, r_block_data, r_function_subprogram, &
                          r_subroutine_subprogram, r_use_stmt, r_function_stmt, r_subroutine_stmt, &
                          r_interface_body, r_language_binding_spec
  implicit none
  external :: put_byte
  type(buffer) :: output
  integer :: n, i, w_intrinsic
  call open_front_end()
  call read_program()
  call find_directives()
  call enter_text(spelling, 'intrinsic', w_intrinsic)
  call open_buffer(output, 100000)
  n = node(1)%child
  do while (n > 0)
    call describe_unit(n)
    n = node(n)%next
  end do
  do n = 1, nodes
    if (node(n)%kind == r_use_stmt) call describe_use(node(n)%token + 1)
  end do
  call describe_bindings(1, 0, 0)
  call open_module_interfaces(.not. keeps_file_calls)
  n = node(1)%child
  do while (n > 0)
    if (node(n)%kind == r_module) then
      call describe('interface ', node(n)%token + 1)
      call write_module_interface(n, output)
    end if
    n = node(n)%next
  end do
  do i = 1, output%length
    call put_byte(ichar(output%c(i)))
  end do

contains

  subroutine describe(what, t)                       ! t: token with the name, 0: none
    character(len=*), intent(in) :: what
    integer, intent(in) :: t
    call put_text(output, what)
    if (t > 0) call put_name(output, spelling, token(t)%value)
    call put_byte_to(output, 10)
  end subroutine describe

  subroutine describe_unit(n)
    integer, intent(in) :: n
    integer :: t, first
    first = node(n)%child
    select case (node(n)%kind)
    case (r_module)
      call describe('module ', node(n)%token + 1)
    case (r_submodule)                               ! submodule (a:b) c
      t = node(n)%token + 2
      call put_text(output, 'submodule ')
      call put_name(output, spelling, token(t)%value)
      call put_byte_to(output, 32)
      if (is_symbol(t + 1, ':', ' ')) t = t + 2
      call put_name(output, spelling, token(t)%value)
      call describe(' ', t + 2)
    case (r_main_program)
      if (first > 0) then
        if (node(first)%kind == r_program_stmt) then
          call describe('program ', node(first)%token + 1)
          return
        end if
      end if
      call describe('program main', 0)
    case (r_block_data)
      call describe('data', 0)
    case (r_function_subprogram, r_subroutine_subprogram)
      do t = node(first)%token, node(first)%behind - 1
        if (token(t)%kind /= k_name .or. .not. names_procedure(t)) cycle
        call describe('procedure ', t + 1)
        return
      end do
    end select
  end subroutine describe_unit

  function names_procedure(t) result(answer)         ! the word subroutine or function
    integer, intent(in) :: t
    logical :: answer
    integer :: w_function, w_subroutine
    call enter_text(spelling, 'function', w_function)
    call enter_text(spelling, 'subroutine', w_subroutine)
    answer = token(t)%value == w_function .or. token(t)%value == w_subroutine
  end function names_procedure

  subroutine describe_use(first)                     ! token behind the word use
    integer, intent(in) :: first
    integer :: t
    t = first
    if (is_symbol(t, ',', ' ')) then
      if (token(t + 1)%value == w_intrinsic) return
      t = t + 2
    end if
    if (is_symbol(t, ':', ':')) t = t + 1
    call describe('use ', t)
  end subroutine describe_use

  recursive subroutine describe_bindings(n, unit, statement)
    integer, intent(in) :: n, unit, statement        ! unit: the procedure or interface around it, statement: its first one
    integer :: child, inner, first
    if (node(n)%kind == r_language_binding_spec .and. unit > 0 .and. statement > 0) then    ! a variable with bind(c) has none
      if (node(unit)%kind == r_interface_body) then
        call put_text(output, 'wants ')
      else
        call put_text(output, 'binds ')
      end if
      call put_binding(n, statement)
      return
    end if
    inner = unit
    first = statement
    if (node(n)%kind == r_interface_body .or. node(n)%kind == r_function_subprogram .or. &
        node(n)%kind == r_subroutine_subprogram) inner = n
    if (node(n)%kind == r_function_stmt .or. node(n)%kind == r_subroutine_stmt) first = n
    child = node(n)%child
    do while (child > 0)
      call describe_bindings(child, inner, first)
      child = node(child)%next
    end do
  end subroutine describe_bindings

  subroutine put_binding(n, statement)               ! bind(c, name = 'text')
    integer, intent(in) :: n, statement
    integer :: t, at, code
    do t = node(n)%token, node(n)%behind - 1
      if (token(t)%kind /= k_text) cycle
      at = 0
      do
        call next_character(t, 1, at, code)
        if (at == 0) exit
        call put_byte_to(output, code)
      end do
      call put_byte_to(output, 10)
      return
    end do
    do t = node(statement)%token, node(statement)%behind - 1
      if (token(t)%kind /= k_name .or. .not. names_procedure(t)) cycle
      call describe('', t + 1)
      return
    end do
    call put_byte_to(output, 10)
  end subroutine put_binding

end program describe_file
