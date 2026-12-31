!> What the generation of code needs besides the meaning that FortFront finds.
!>
!> procedure(f) :: g without the attribute pointer names an external procedure with the arguments of f.
!>
!> size(a, opt) with an argument of the program that can be absent becomes (present(opt) ? size(a, (opt)) : size(a)).
!> The absent argument stays in the tree as an empty node, so that the positions of the others remain. A mask without memory
!> is absent, too: sum(a, mask=m) becomes (allocated(m) ? sum(a, mask=(m)) : sum(a)).
module completed_meaning
  use tree, only: node, nodes, new_node, e_name, e_named, e_member, e_empty, e_parentheses, e_choice, e_intrinsic
  use symbols, only: global_scope, symbol, symbols_used, t_logical, is_procedure_kind, s_variable, s_function, s_subroutine, &
               s_intrinsic
  use references, only: interface_of
  use fortran_tokens, only: token, spelling
  use messages, only: is_linked
  use intrinsics, only: intrinsic, argument, i_present, i_null, i_allocated, i_associated, c_inquiry, c_elemental, c_reduction, &
                        i_size, &
                        i_lbound, i_ubound, x_nothing, i_maxloc, i_minloc, i_findloc
  use fortran_layout, only: find_specific, is_length_given
  implicit none
  private
  public :: choose_missing_arguments, find_external_procedures

contains

  subroutine find_external_procedures()
    integer :: s, p
    do s = 1, symbols_used
      if (symbol(s)%kind /= s_variable .or. .not. symbol(s)%is_procedure .or. symbol(s)%is_pointer .or. symbol(s)%address > 0) cycle
      if (symbol(s)%argument > 0 .or. symbol(s)%token == 0) cycle
      p = interface_of(s)
      if (p > 0 .and. p /= s) then
        if (symbol(p)%kind == s_intrinsic) call find_specific(p)               ! procedure(nint) :: s
        if (is_procedure_kind(p)) then
          symbol(s)%type = symbol(p)%type
          symbol(s)%rank = symbol(p)%rank
          symbol(s)%inner = symbol(p)%inner
          symbol(s)%arguments = symbol(p)%arguments
          symbol(s)%result = symbol(p)%result
          symbol(s)%is_elemental = symbol(p)%is_elemental
          symbol(s)%is_pure = symbol(p)%is_pure
        end if
      end if
      symbol(s)%kind = s_subroutine
      if (symbol(s)%type > 0) symbol(s)%kind = s_function
      symbol(s)%is_procedure = .false.
      symbol(s)%is_external = .true.
      symbol(s)%is_saved = .false.
      symbol(s)%target = 0
    end do
    if (is_linked) call find_definitions()
  end subroutine find_external_procedures

  ! external :: s, or only a call, and s stands in another file of the program: its arguments are known. Old programs give others
  subroutine find_definitions()
    integer :: s, d, i
    integer, allocatable :: definition(:)            ! for each name
    allocate (definition(spelling%count))
    do i = 1, spelling%count
      definition(i) = 0
    end do
    do s = 1, symbols_used
      if (.not. is_procedure_kind(s) .or. symbol(s)%scope /= global_scope .or. symbol(s)%arguments < 0) cycle
      if (symbol(s)%name > 0 .and. symbol(s)%inner > 0) definition(symbol(s)%name) = s
    end do
    do s = 1, symbols_used
      if (.not. is_procedure_kind(s) .or. .not. symbol(s)%is_external .or. symbol(s)%arguments >= 0) cycle
      if (symbol(s)%name == 0 .or. symbol(s)%argument > 0) cycle
      d = definition(symbol(s)%name)
      if (d == 0) cycle
      symbol(s)%inner = symbol(d)%inner
      symbol(s)%arguments = symbol(d)%arguments
      symbol(s)%result = symbol(d)%result
      if (symbol(d)%type > 0) then
        if (.not. (is_length_given(d) .and. symbol(s)%type > 0)) symbol(s)%type = symbol(d)%type
      end if
    end do
  end subroutine find_definitions

  !> The intrinsic function that tells whether the program gives this argument, 0: it always does. The first test puts the
  !> name in parentheses, so that an optional and allocatable one gets two tests
  function test_of(n, number) result(test)
    integer, intent(in) :: n, number
    integer :: test, value
    test = 0
    value = n
    if (node(n)%kind == e_parentheses) value = node(n)%child
    if (node(value)%kind /= e_name .and. node(value)%kind /= e_member) return
    if (node(value)%symbol == 0) return
    if (node(value)%kind == e_name .and. symbol(node(value)%symbol)%is_optional) then
      if (value == n) test = i_present
      if (value == n) return
    else if (value /= n) then
      return
    end if
    if (intrinsic(number)%class /= c_reduction .and. number /= i_maxloc .and. number /= i_minloc .and. number /= i_findloc) return
    if (node(value)%rank /= symbol(node(value)%symbol)%rank) return
    if (symbol(node(value)%symbol)%is_allocatable) test = i_allocated
    if (symbol(node(value)%symbol)%is_pointer) test = i_associated
  end function test_of

  !> Whether the procedure can do without the argument a, which stands at this place
  function is_dispensable(number, a, place) result(answer)
    integer, intent(in) :: number, a, place
    logical :: answer
    integer :: i, row
    row = min(place, intrinsic(number)%count)
    if (node(a)%kind == e_named) then
      do i = 1, intrinsic(number)%count
        if (argument(intrinsic(number)%first + i - 1)%name == token(node(a)%token)%value) row = i
      end do
    end if
    answer = argument(intrinsic(number)%first + row - 1)%is_optional
  end function is_dispensable

  !> An elemental procedure takes its shape from this argument alone, so the program always gives it (F2023 15.5.2.13)
  function is_only_array(n, a, value) result(answer)
    integer, intent(in) :: n, a, value               ! value: a without its name
    logical :: answer
    integer :: other, content
    answer = intrinsic(node(n)%symbol)%class == c_elemental .and. node(value)%rank > 0
    other = node(node(n)%child)%next
    do while (other > 0 .and. answer)
      content = other
      if (node(other)%kind == e_named) content = node(other)%child
      if (other /= a .and. node(content)%rank > 0) answer = .false.
      other = node(other)%next
    end do
  end function is_only_array

  !> The first such argument that can be absent, 0: none
  function missing_argument(n) result(a)
    integer, intent(in) :: n
    integer :: a, value, place, number
    number = node(n)%symbol
    a = 0
    if (number == i_present .or. number == i_null .or. number == i_allocated .or. number == i_associated) return
    if (intrinsic(number)%result == x_nothing) return
    if (intrinsic(number)%class == c_inquiry .and. number /= i_size .and. number /= i_lbound .and. number /= i_ubound) return
    place = 1
    a = node(node(n)%child)%next
    do while (a > 0)
      value = a
      if (node(a)%kind == e_named) value = node(a)%child
      if (is_dispensable(number, a, place)) then
        if (test_of(value, number) > 0 .and. .not. is_only_array(n, a, value)) return
      end if
      place = place + 1
      a = node(a)%next
    end do
  end function missing_argument

  subroutine copy_node(n, copy)
    integer, intent(in) :: n
    integer, intent(out) :: copy
    call new_node((node(n)%kind), (node(n)%token), copy)
    node(copy) = node(n)
    node(copy)%next = 0
  end subroutine copy_node

  !> The same call, in which the argument is there or not
  subroutine copy_call(n, chosen, is_there, copy)
    integer, intent(in) :: n, chosen
    logical, intent(in) :: is_there
    integer, intent(out) :: copy
    integer :: a, part, before, value, inner
    call copy_node(n, copy)
    before = 0
    a = node(n)%child
    do while (a > 0)
      call copy_node(a, part)
      if (before == 0) node(copy)%child = part
      if (before > 0) node(before)%next = part
      if (a == chosen) then
        value = part
        if (node(a)%kind == e_named) then
          call copy_node((node(a)%child), value)
          node(part)%child = value
        end if
        if (is_there) then
          call copy_node(value, inner)
          node(value)%kind = e_parentheses
          node(value)%child = inner
          node(value)%last = inner
          node(value)%symbol = 0
        else
          node(value)%kind = e_empty
          node(value)%rank = 0
          node(value)%symbol = 0
        end if
      end if
      node(copy)%last = part
      before = part
      a = node(a)%next
    end do
  end subroutine copy_call

  subroutine choose_missing_arguments()
    integer :: n, a, value, object, condition, name, with, without
    n = 1
    do while (n <= nodes)                            ! the new calls can have another such argument
      a = 0
      if (node(n)%kind == e_intrinsic) a = missing_argument(n)
      if (a > 0) then
        value = a
        if (node(a)%kind == e_named) value = node(a)%child
        call copy_call(n, a, .true., with)
        call copy_call(n, a, .false., without)
        call new_node(e_intrinsic, (node(n)%token), condition)
        node(condition)%symbol = test_of(value, (node(n)%symbol))
        node(condition)%type = t_logical
        call copy_node((node(n)%child), name)
        node(condition)%child = name
        if (node(value)%kind == e_parentheses) value = node(value)%child
        call copy_node(value, object)
        node(name)%next = object
        node(condition)%last = object
        node(condition)%next = with
        node(with)%next = without
        node(n)%kind = e_choice
        node(n)%symbol = 0
        node(n)%child = condition
        node(n)%last = without
      end if
      n = n + 1
    end do
  end subroutine choose_missing_arguments

end module completed_meaning
