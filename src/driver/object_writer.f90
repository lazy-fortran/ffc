!> Makes an object file in the format ELF, for macOS that of Mach-O, from text in the language of A2, see fortseed/docs/assembly.md, and these statements:
!>   .procedure NAME          a label for calls. In front of it stand 8 bytes for c_address: the distances to NAME.twin and NAME.place.
!>                            On ARM64 they stand behind the first instruction, which jumps over them
!>   .data NAME ALIGNMENT     a label for the bytes and .word up to .end
!>   .word NAME NUMBER        an address and a number to add
!>   .common NAME BYTES ALIGNMENT "NAME FOR C"
!>   .same NAME "NAME FOR C"     data of another object file
!>   .global NAME             other object files see it. .weak NAME: they may have it, too
!>   .init NAME               the address of a procedure without arguments that C calls at the start
!>   .fini NAME               the same for the end
!>   .loop                    in front of the first label of a loop that is worth a good place, .again: behind its last jump
!> Behind the label c_names stands the table that c_calls describes. A name that is not defined is one of another object file.
module object_writer
  use, intrinsic :: iso_fortran_env, only: int64
  use object_parts
  use arm64_statements, only: take_arm64_instruction, begin_arm64_procedure, align_arm64_code, note_heads, has_places_for_missing
  use mach_o_writer, only: write_mach_o
  implicit none
  private
  public :: assemble, defined_names, choose_target

  logical :: is_arm64 = .false., is_macos = .false.
  integer :: loop_alignment = 16                     ! of all instructions

contains

  !> target: x86_64-linux, aarch64-linux or aarch64-macos
  subroutine choose_target(target)
    character(len=*), intent(in) :: target
    is_arm64 = index(target, 'aarch64') == 1
    is_macos = index(target, '-macos') > 0
    has_places_for_missing = is_macos
  end subroutine choose_target

  !> source: what a later translation of the whole program needs, can be empty
  subroutine assemble(text, source, object, mistake)
    character(len=*), intent(in) :: text, source
    character(len=:), allocatable, intent(out) :: object
    character(len=:), allocatable, intent(out) :: mistake     !! empty: none
    integer :: at
    mistake = ''
    call open_all(len(text))
    loop_alignment = 16
    if (is_arm64) call note_heads(text)
    if (is_macos) call put(data, repeat(achar(0), 16))          ! ld joins no name with others that is the first one of a section
    at = 1
    do
      call skip(text, at)
      if (at > len(text)) exit
      call take_statement(text, at, mistake)
      if (mistake /= '') return
    end do
    if (is_macos) then
      call write_mach_o(source, object, mistake)
    else
      call write_object(source, object, mistake)
    end if
  end subroutine assemble

  ! ------ Statements

  subroutine take_statement(text, at, mistake)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    character(len=:), allocatable, intent(inout) :: mistake
    integer :: first, last, a, b
    integer(int64) :: n
    logical :: is_known
    select case (text(at:at))
    case (':')
      at = at + 1
      a = next_name(text, at)
      if (spelling(a) == 'c_names') then
        call take_table(text, at)
      else
        call define(a, s_text, int(code%length, int64))
      end if
      return
    case ('>')
      at = at + 1
      a = next_name(text, at)
      if (is_arm64) then
        call add_fix(f_behind, s_text, int(code%length, int64), a, 0_int64)
        call put(code, repeat(achar(0), 4))
      else
        call put_distance(a)
      end if
      return
    case ('"')
      last = at + index(text(at + 1:), '"')
      call put(code, text(at + 1:last - 1))
      at = last + 1
      return
    end select
    call take_word(text, at, first, last)
    if (last == first + 1) then
      a = digit(text(first:first))
      b = digit(text(last:last))
      if (a >= 0 .and. b >= 0) then
        if (is_in_data) then
          call begin_values()
          call put(data, achar(16*a + b))
        else
          call put(code, achar(16*a + b))
        end if
        return
      end if
    end if
    if (is_arm64) then
      call take_arm64_instruction(text(first:last), text, at, is_known)
      if (is_known) return
    end if
    select case (text(first:last))
    case ('set')
      a = next_register(text, at)
      n = next_number(text, at)
      if (n >= 0 .and. n <= 4294967295_int64) then
        call put_bytes(code, [65, 184 + a])
        call put(code, low_first(n, 4))
      else if (n >= -2147483648_int64 .and. n < 0) then
        call put_bytes(code, [73, 199, 192 + a])
        call put(code, low_first(n, 4))
      else
        call put_bytes(code, [73, 184 + a])
        call put(code, low_first(n, 8))
      end if
    case ('copy')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 137, 192 + 8*b + a])
    case ('add')
      call registers(text, at, a, b)
      if (b /= 6) call put_bytes(code, [77, 1, 192 + 8*b + a])         ! t6 would be 0 here and is free for values
    case ('add_number')
      a = next_register(text, at)
      call with_number(129, 192 + a, signed(next_number(text, at)))
    case ('subtract')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 41, 192 + 8*b + a])
    case ('multiply')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 15, 175, 192 + 8*a + b])
    case ('divide', 'remainder')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 192 + 8*a, 72, 153, 73, 247, 248 + b])          ! mov rax, a. cqo. idiv b
      if (text(first:first) == 'd') call put_bytes(code, [73, 137, 192 + a])
      if (text(first:first) == 'r') call put_bytes(code, [73, 137, 208 + a])
    case ('and')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 33, 192 + 8*b + a])
    case ('or')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 9, 192 + 8*b + a])
    case ('xor')
      call registers(text, at, a, b)
      call put_bytes(code, [77, 49, 192 + 8*b + a])
    case ('shift_left')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 193 + 8*b, 73, 211, 224 + a])
    case ('shift_right')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 193 + 8*b, 73, 211, 232 + a])
    case ('shift_right_signed')
      call registers(text, at, a, b)
      call put_bytes(code, [76, 137, 193 + 8*b, 73, 211, 248 + a])
    case ('extend32')
      a = next_register(text, at)
      call put_bytes(code, [77, 99, 192 + 9*a])
    case ('equal')
      call compare(text, at, 148)
    case ('less')
      call compare(text, at, 156)
    case ('less_equal')
      call compare(text, at, 158)
    case ('load8')
      call access(text, at, [77, 15, 182])
    case ('load32')
      call access(text, at, [77, 99])
    case ('load64')
      call access(text, at, [77, 139])
    case ('store8')
      call access(text, at, [69, 136])
    case ('store32')
      call access(text, at, [69, 137])
    case ('store64')
      call access(text, at, [77, 137])
    case ('address')                                 ! lea a, [rip + n]. mov a, [rip + n] for a name of another object file
      a = next_register(text, at)
      call put_bytes(code, [76, 141, 5 + 8*a, 0, 0, 0, 0])
      b = next_name(text, at)
      call add_fix(f_address, s_text, int(code%length - 4, int64), b, 0_int64)
    case ('address_in')                              ! the same for register 0 to 15 of x86-64
      a = int(next_number(text, at))
      call put_bytes(code, [72 + 4*(a/8), 141, 5 + 8*iand(a, 7), 0, 0, 0, 0])
      b = next_name(text, at)
      call add_fix(f_address, s_text, int(code%length - 4, int64), b, 0_int64)
    case ('jump')
      call put_bytes(code, [233])
      call put_distance(next_name(text, at))
    case ('jump_equal')
      call jump_with(text, at, 132)
    case ('jump_not_equal')
      call jump_with(text, at, 133)
    case ('jump_less')
      call jump_with(text, at, 140)
    case ('jump_less_equal')
      call jump_with(text, at, 142)
    case ('jump_outside')
      call jump_with(text, at, 131)
    case ('jump_outside_number')
      call jump_number(text, at, 131)
    case ('jump_is')
      call jump_number(text, at, 132)
    case ('jump_is_not')
      call jump_number(text, at, 133)
    case ('call')
      call put_bytes(code, [232])
      call put_distance(next_name(text, at))
    case ('call_address')
      a = next_register(text, at)
      call put_bytes(code, [65, 255, 208 + a])
    case ('jump_address')
      a = next_register(text, at)
      call put_bytes(code, [65, 255, 224 + a])
    case ('return')
      call put_bytes(code, [195])
    case ('push')
      a = next_register(text, at)
      call put_bytes(code, [65, 80 + a])
    case ('pop')
      a = next_register(text, at)
      call put_bytes(code, [65, 88 + a])
    case ('stack_to')
      a = next_register(text, at)
      call put_bytes(code, [73, 137, 224 + a])
    case ('stack_from')
      a = next_register(text, at)
      call put_bytes(code, [76, 137, 196 + 8*a])
    case ('reserve')
      call put_bytes(code, [72, 129, 236])
      call put(code, low_first(next_number(text, at), 4))
    case ('drop')
      call put_bytes(code, [72, 129, 196])
      call put(code, low_first(next_number(text, at), 4))
    case ('zeros')
      n = next_number(text, at)
      if (.not. is_in_data) then
        call put(code, repeat(achar(0), int(n)))
      else if (has_values) then
        call put(data, repeat(achar(0), int(n)))
      else
        zeros = zeros + n
      end if
    case ('.word')
      a = next_name(text, at)
      n = next_number(text, at)
      call begin_values()
      call add_fix(f_word, s_data, int(data%length, int64), a, n)
      call put(data, repeat(achar(0), 8))
    case ('.loop')
      if (is_arm64) call align_arm64_code()
      if (.not. is_arm64) call align_loop(text, at)
    case ('.again')                                  ! the end of the loop, for bytes_of_loop
    case ('.procedure')
      if (is_arm64) then
        call begin_arm64_procedure(next_name(text, at))
      else
        call begin_procedure(next_name(text, at))
      end if
    case ('.data')
      data_name = next_name(text, at)
      data_alignment = next_number(text, at)
      largest_alignment = max(largest_alignment, data_alignment)
      zeros = 0
      has_values = .false.
      is_in_data = .true.
    case ('.end')
      if (.not. has_values) then
        empty_bytes = aligned(empty_bytes, data_alignment)
        call define(data_name, s_bss, empty_bytes)
        name(data_name)%bytes = zeros
        empty_bytes = empty_bytes + zeros
      end if
      is_in_data = .false.
    case ('.common')
      a = next_name(text, at)
      name(a)%bytes = next_number(text, at)
      name(a)%alignment = next_number(text, at)
      name(a)%section = s_common
      name(a)%binding = b_global
      export = [export, export_record(a, next_string(text, at))]
    case ('.same')
      a = next_name(text, at)
      export = [export, export_record(a, next_string(text, at))]
      name(a)%section = s_common
      name(export(size(export))%name)%is_same = .true.
    case ('.global')
      a = next_name(text, at)
      name(a)%binding = b_global
    case ('.weak')
      a = next_name(text, at)
      name(a)%binding = b_weak
    case ('.init')
      start = [start, next_name(text, at)]
    case ('.fini')
      finish = [finish, next_name(text, at)]
    case default
      mistake = 'no instruction: '//text(max(1, first - 60):min(len(text), first + 20))
    end select
  end subroutine take_statement

  ! A processor keeps decoded instructions by pieces of 64 bytes, those of Intel up to 2020 none of a piece of 32 bytes that a
  ! jump touches the end of. So a short loop stands in as few pieces as possible, its last instructions within one of 32
  subroutine align_loop(text, at)
    character(len=*), intent(in) :: text
    integer, intent(in) :: at
    integer, parameter :: piece = 64, last_bytes = 9 ! a comparison and its jump
    integer :: bytes, first, gap, skipped, least
    bytes = bytes_of_loop(text, at)
    if (bytes == 0) return
    least = (bytes + piece - 1)/piece
    gap = 0
    do skipped = 0, piece - 1
      first = mod(code%length + skipped, piece)
      if ((first + bytes + piece - 1)/piece > least) cycle
      if (gap == 0) gap = skipped + 1                ! the first one that stands in few pieces
      if ((first + bytes)/32 == (first + bytes - last_bytes)/32) then
        gap = skipped + 1
        exit
      end if
    end do
    skipped = gap - 1
    loop_alignment = piece
    do while (skipped > 0)
      select case (min(skipped, 9))                  ! one instruction without effect
      case (1)
        call put_bytes(code, [144])
      case (2)
        call put_bytes(code, [102, 144])
      case (3)
        call put_bytes(code, [15, 31, 0])
      case (4)
        call put_bytes(code, [15, 31, 64, 0])
      case (5)
        call put_bytes(code, [15, 31, 68, 0, 0])
      case (6)
        call put_bytes(code, [102, 15, 31, 68, 0, 0])
      case (7)
        call put_bytes(code, [15, 31, 128, 0, 0, 0, 0])
      case (8)
        call put_bytes(code, [15, 31, 132, 0, 0, 0, 0, 0])
      case default
        call put_bytes(code, [102, 15, 31, 132, 0, 0, 0, 0, 0])
      end select
      skipped = skipped - min(skipped, 9)
    end do
  end subroutine align_loop

  integer function bytes_of_loop(text, start) result(bytes)    ! up to .again. 0: more than 256, or not only bytes and distances
    character(len=*), intent(in) :: text
    integer, intent(in) :: start
    integer, parameter :: most = 256
    integer :: at, first, last
    bytes = 0
    at = start
    do while (bytes <= most)
      do while (at <= len(text))
        if (text(at:at) /= ' ' .and. text(at:at) /= achar(10)) exit
        at = at + 1
      end do
      if (at > len(text)) exit
      call take_word(text, at, first, last)
      if (text(first:first) == ':') cycle
      if (text(first:first) == '>') then
        bytes = bytes + 4
      else if (last == first + 1) then
        bytes = bytes + 1
      else if (text(first:last) == '.again') then
        return
      else if (text(first:last) == 'jump') then
        call take_word(text, at, first, last)
        bytes = bytes + 5
      else if (text(first:last) == 'address_in') then
        call take_word(text, at, first, last)
        call take_word(text, at, first, last)
        bytes = bytes + 7
      else
        exit
      end if
    end do
    bytes = 0
  end function bytes_of_loop

  subroutine put_distance(n)                         ! from the end of these 4 bytes
    integer, intent(in) :: n
    call add_fix(f_distance, s_text, int(code%length, int64), n, 0_int64)
    call put(code, repeat(achar(0), 4))
  end subroutine put_distance

  subroutine with_number(byte, last, n)              ! 49 81 ..: an operation with a number, short if 8 bits are enough
    integer, intent(in) :: byte, last
    integer(int64), intent(in) :: n
    if (n >= -128 .and. n <= 127) then
      call put_bytes(code, [73, byte + 2, last])
      call put(code, low_first(n, 1))
    else
      call put_bytes(code, [73, byte, last])
      call put(code, low_first(n, 4))
    end if
  end subroutine with_number

  subroutine compare(text, at, condition)            ! cmp a, b. setcc al. movzx a, al
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a, b
    call registers(text, at, a, b)
    call put_bytes(code, [77, 57, 192 + 8*b + a, 15, condition, 192, 76, 15, 182, 192 + 8*a])
  end subroutine compare

  subroutine access(text, at, instruction)           ! register, memory at register + n
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: instruction(:)
    integer :: a, b, form
    integer(int64) :: n
    call registers(text, at, a, b)
    n = signed(next_number(text, at))
    form = 128
    if (n >= -128 .and. n <= 127) form = 64
    if (n == 0 .and. b /= 5) form = 0
    call put_bytes(code, instruction)
    call put_bytes(code, [form + 8*a + b])
    if (b == 4) call put_bytes(code, [36])
    if (form == 64) call put(code, low_first(n, 1))
    if (form == 128) call put(code, low_first(n, 4))
  end subroutine access

  subroutine jump_with(text, at, condition)          ! cmp a, b. jcc
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a, b
    call registers(text, at, a, b)
    call put_bytes(code, [77, 57, 192 + 8*b + a, 15, condition])
    call put_distance(next_name(text, at))
  end subroutine jump_with

  subroutine jump_number(text, at, condition)        ! cmp a, n. jcc
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer, intent(in) :: condition
    integer :: a
    a = next_register(text, at)
    call with_number(129, 248 + a, signed(next_number(text, at)))
    call put_bytes(code, [15, condition])
    call put_distance(next_name(text, at))
  end subroutine jump_number

  subroutine begin_procedure(n)
    integer, intent(in) :: n
    integer(int64) :: entry
    call put(code, repeat(char(204), int(modulo(-code%length - 8, 16))))
    entry = code%length + 8
    call add_fix(f_optional, s_text, entry - 8, number_of(spelling(n)//'.twin'), entry)
    call add_fix(f_optional, s_text, entry - 4, number_of(spelling(n)//'.place'), entry)
    call put(code, repeat(achar(0), 8))
    call define(n, s_text, entry)
    name(n)%is_procedure = .true.
  end subroutine begin_procedure

  subroutine take_table(text, at)
    character(len=*), intent(in) :: text
    integer, intent(inout) :: at
    integer(int64) :: kind
    integer :: label, n
    do
      call skip(text, at)
      if (at > len(text)) return
      kind = next_number(text, at)
      if (kind == 0) return
      call skip(text, at)
      at = at + 1                                    ! >
      label = next_name(text, at)
      select case (int(kind))
      case (1, 5)
        n = next_string(text, at)
        if (kind == 1) name(n)%binding = b_global
        if (name(n)%binding == b_local) name(n)%binding = b_weak
        call add_fix(f_got, s_text, int(label, int64), n, 0_int64)   ! the place of the label is known later
      case (2)
        call add_fix(f_got, s_text, int(label, int64), 0, 0_int64)
      case (3)
        n = next_string(text, at)
        export = [export, export_record(label, n)]
      case (4)
        has_thread_memory = .true.
        call add_fix(f_thread, s_text, int(label, int64), 0, 0_int64)
      end select
      if (next_number(text, at) /= 0) return         ! the byte behind the name
    end do
  end subroutine take_table

  ! ------ The file

  subroutine write_object(source, object, mistake)
    character(len=*), intent(in) :: source
    character(len=:), allocatable, intent(out) :: object
    character(len=:), allocatable, intent(inout) :: mistake
    integer, parameter :: r_64 = 1, r_pc32 = 2, r_plt32 = 4, r_gotpcrel = 9, r_gottpoff = 22, r_gotpcrelx = 42
    integer, parameter :: r_arm_64 = 257, r_page = 275, r_in_page = 277, r_jump = 282, r_call = 283, r_got_page = 311, &
                          r_got_in_page = 312
    integer, parameter :: sections = 16
    integer, parameter :: large_section = 268435456  ! the linker puts it behind all others, which then stay within reach
    type(byte_list) :: symbols, strings, code_places, data_places, start_places, finish_places, section_names, out
    integer(int64) :: place, begin(sections), bytes(sections), table
    integer :: i, n, symbol, sections_first, address_type

    address_type = merge(r_arm_64, r_64, is_arm64)
    call clear(symbols, 24*(count + 8))
    call clear(strings, names%length + count + 8)
    call clear(code_places, 24*(fixes/2 + 8))
    call clear(data_places, 24*(fixes/2 + 8))
    call clear(start_places, 24*(size(start) + 1))
    call clear(finish_places, 24*(size(finish) + 1))
    call clear(section_names, 200)
    call put(strings, achar(0))
    symbol = 0
    call add_symbol(0, 0, 0, 0_int64, 0_int64)
    call add_symbol(0, 3, 1, 0_int64, 0_int64)       ! the sections .text, .data, .bss, .tbss
    call add_symbol(0, 3, 2, 0_int64, 0_int64)
    call add_symbol(0, 3, 3, 0_int64, 0_int64)
    call add_symbol(0, 6, 4, 0_int64, 0_int64)
    sections_first = symbol

    call join_exports()
    do i = 1, count
      if (is_for_others(i)) call add_name(i)
    end do
    do i = 1, count
      if (name(i)%number >= 0) cycle
      name(i)%number = name(-name(i)%number)%number
    end do

    do i = 1, fixes
      associate (f => fix(i))
        n = f%name
        if (is_arm64 .and. (f%kind == f_distance .or. f%kind == f_address)) then
          call fix_arm64(f)
          cycle
        end if
        select case (f%kind)
        case (f_near)
          call set_near(f, mistake)
        case (f_behind)
          if (name(n)%section /= s_text) mistake = 'no place '//spelling(n)
          code%c(f%place + 1:f%place + 4) = low_first(name(n)%place - f%place - 4, 4)
        case (f_optional)
          if (name(f%name)%section /= s_text) cycle
          code%c(f%place + 1:f%place + 4) = low_first(name(f%name)%place - f%number, 4)
        case (f_distance)
          if (name(f%name)%section == s_text .and. name(f%name)%binding /= b_weak) then
            code%c(f%place + 1:f%place + 4) = low_first(name(f%name)%place - f%place - 4, 4)
          else
            call add_place(code_places, f%place, r_plt32, symbol_of(f%name), -4_int64)
          end if
        case (f_address)
          if (is_elsewhere(n)) then
            code%c(f%place - 1:f%place - 1) = char(139)
            call add_place(code_places, f%place, r_gotpcrelx, symbol_of(n), -4_int64)
          else if (name(n)%section == s_text) then
            code%c(f%place + 1:f%place + 4) = low_first(name(n)%place - f%place - 4, 4)
          else
            call add_place(code_places, f%place, r_pc32, name(n)%section, name(n)%place - 4)
          end if
        case (f_word)
          if (is_elsewhere(n)) then
            call add_place(data_places, f%place, address_type, symbol_of(n), f%number)
          else
            call add_place(data_places, f%place, address_type, name(n)%section, name(n)%place + f%number)
          end if
        case (f_got)
          place = name(int(f%place))%place
          if (f%name == 0) then
            code%c(place + 1:place + 4) = low_first(-place - 4, 4)
          else
            call add_place(code_places, place, r_gotpcrel, symbol_of(f%name), -4_int64)
          end if
        case (f_thread)
          call add_place(code_places, name(int(f%place))%place, r_gottpoff, 4, -4_int64)
        end select
      end associate
    end do
    do i = 1, size(start)
      call add_place(start_places, 8_int64*(i - 1), address_type, s_text, name(start(i))%place)
    end do
    do i = 1, size(finish)
      call add_place(finish_places, 8_int64*(i - 1), address_type, s_text, name(finish(i))%place)
    end do
    do i = 1, size(start) + size(finish)
      if (i <= size(start)) n = start(i)
      if (i > size(start)) n = finish(i - size(start))
      if (name(n)%section /= s_text) mistake = 'no procedure '//spelling(n)
    end do

    call clear(out, code%length + data%length + symbols%length + strings%length + code_places%length + data_places%length + &
               len(source) + 4000)
    call put(out, achar(127)//'ELF'//achar(2)//achar(1)//achar(1)//repeat(achar(0), 9))
    call put(out, word(1, 2)//word(merge(183, 62, is_arm64), 2)//word(1, 4)//repeat(achar(0), 24))
    call put(out, word(0, 4)//word(64, 2)//word(0, 4)//word(64, 2)//word(sections, 2)//word(sections - 1, 2))
    call add_contents(2, code%c(:code%length))
    call add_contents(3, data%c(:data%length))
    begin(4) = out%length
    bytes(4) = empty_bytes
    begin(5) = out%length
    bytes(5) = merge(thread_bytes, 0, has_thread_memory)
    call add_contents(6, repeat(achar(0), 8*size(start)))
    call add_contents(7, code_places%c(:code_places%length))
    call add_contents(8, data_places%c(:data_places%length))
    call add_contents(9, start_places%c(:start_places%length))
    call add_contents(10, symbols%c(:symbols%length))
    call add_contents(11, strings%c(:strings%length))
    call add_contents(12, source)
    call add_contents(13, '')
    call add_contents(14, repeat(achar(0), 8*size(finish)))
    call add_contents(15, finish_places%c(:finish_places%length))
    begin(1) = 0
    bytes(1) = 0
    call clear(code_places, 64*sections)             ! the table of sections
    call add_section(1, '', 0, 0, 0, 0, 0, 0)
    call add_section(2, '.text', 1, 6, 0, 0, loop_alignment, 0)
    call add_section(3, '.data', 1, 3, 0, 0, int(largest_alignment), 0)
    if (bytes(4) < 1073741824) call add_section(4, '.bss', 8, 3, 0, 0, int(largest_alignment), 0)
    if (bytes(4) >= 1073741824) call add_section(4, '.lbss', 8, large_section + 3, 0, 0, int(largest_alignment), 0)
    call add_section(5, '.tbss', 8, 1027, 0, 0, 16, 0)
    call add_section(6, '.init_array', 14, 3, 0, 0, 8, 8)
    call add_section(7, '.rela.text', 4, 64, 9, 1, 8, 24)
    call add_section(8, '.rela.data', 4, 64, 9, 2, 8, 24)
    call add_section(9, '.rela.init_array', 4, 64, 9, 5, 8, 24)
    call add_section(10, '.symtab', 2, 0, 10, sections_first, 8, 24)
    call add_section(11, '.strtab', 3, 0, 0, 0, 1, 0)
    call add_section(12, '.fortran', 1, 0, 0, 0, 1, 0)
    call add_section(13, '.note.GNU-stack', 1, 0, 0, 0, 1, 0)
    call add_section(14, '.fini_array', 15, 3, 0, 0, 8, 8)
    call add_section(15, '.rela.fini_array', 4, 64, 9, 13, 8, 24)
    begin(16) = 0
    bytes(16) = 0
    call add_section(16, '.shstrtab', 3, 0, 0, 0, 1, 0)
    call add_contents(16, section_names%c(:section_names%length))
    code_places%c(64*15 + 25:64*15 + 32) = low_first(begin(16), 8)
    code_places%c(64*15 + 33:64*15 + 40) = low_first(bytes(16), 8)
    call put(out, repeat(achar(0), modulo(-out%length, 8)))
    table = out%length
    call put(out, code_places%c(:code_places%length))
    out%c(41:48) = low_first(table, 8)
    object = out%c(:out%length)

  contains

    subroutine add_symbol(string, info, section, value, size)
      integer, intent(in) :: string, info, section
      integer(int64), intent(in) :: value, size
      call put(symbols, word(string, 4)//achar(info)//achar(0)//word(section, 2)//low_first(value, 8)//low_first(size, 8))
      symbol = symbol + 1
    end subroutine add_symbol

    subroutine add_name(n)                           ! that other object files know
      integer, intent(in) :: n
      integer :: string, type, last
      string = strings%length
      if (.not. name(n)%is_known) call put(strings, start_of_name(n))
      last = name(n)%last
      if (name(n)%is_known) last = last - 1
      call put(strings, names%c(name(n)%first:last)//achar(0))
      name(n)%number = symbol
      type = 0
      if (name(n)%section /= s_none) type = merge(2, 1, name(n)%is_procedure)
      if (name(n)%section == s_common) then
        call add_symbol(string, 17, 65522, name(n)%alignment, name(n)%bytes)
      else
        call add_symbol(string, 16*name(n)%binding + type, name(n)%section, name(n)%place, 0_int64)
      end if
    end subroutine add_name

    integer function symbol_of(n)                    ! one that is not defined here gets its symbol at its first use
      integer, intent(in) :: n
      if (name(n)%number == 0) then
        if (name(n)%binding == b_local) name(n)%binding = b_global
        call add_name(n)
      end if
      symbol_of = name(n)%number
    end function symbol_of

    subroutine fix_arm64(f)
      type(fix_record), intent(in) :: f
      integer(int64) :: place
      place = f%place
      if (f%kind == f_distance) then
        if (name(f%name)%section == s_text .and. name(f%name)%binding /= b_weak) then
          call set_branch(place, name(f%name)%place)
        else
          call add_place(code_places, place, merge(r_call, r_jump, iachar(code%c(place + 4:place + 4)) > 127), &
                         symbol_of(f%name), 0_int64)
        end if
      else if (is_elsewhere(f%name)) then
        call make_load(place + 4)
        call add_place(code_places, place, r_got_page, symbol_of(f%name), 0_int64)
        call add_place(code_places, place + 4, r_got_in_page, symbol_of(f%name), 0_int64)
      else if (name(f%name)%section == s_text .and. is_near(place, name(f%name)%place)) then
        call set_near_address(place, name(f%name)%place)
      else
        call add_place(code_places, place, r_page, name(f%name)%section, name(f%name)%place)
        call add_place(code_places, place + 4, r_in_page, name(f%name)%section, name(f%name)%place)
      end if
    end subroutine fix_arm64

    subroutine add_place(list, at, type, symbol, number)
      type(byte_list), intent(inout) :: list
      integer(int64), intent(in) :: at, number
      integer, intent(in) :: type, symbol
      call put(list, low_first(at, 8)//word(type, 4)//word(symbol, 4)//low_first(number, 8))
    end subroutine add_place

    subroutine add_contents(number, s)
      integer, intent(in) :: number
      character(len=*), intent(in) :: s
      call put(out, repeat(achar(0), modulo(-out%length, 16)))
      begin(number) = out%length
      bytes(number) = len(s)
      call put(out, s)
    end subroutine add_contents

    subroutine add_section(number, title, type, flags, link, info, alignment, entry)
      integer, intent(in) :: number, type, flags, link, info, alignment, entry
      character(len=*), intent(in) :: title
      call put(code_places, word(section_names%length, 4)//word(type, 4)//word(flags, 8)//word(0, 8)// &
               low_first(begin(number), 8)//low_first(bytes(number), 8)//word(link, 4)//word(info, 4)// &
               word(alignment, 8)//word(entry, 8))
      call put(section_names, title//achar(0))
    end subroutine add_section
  end subroutine write_object

end module object_writer
